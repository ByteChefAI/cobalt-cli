#!/usr/bin/env python3
"""Export a Scratch-runnable projection of the trained transformer checkpoint.

The defaults retain every layer, attention head, and context position, using
per-tensor 12-bit quantization and narrower dimensions and vocabulary to fit
Scratch's project JSON save limit.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import math
import re
import uuid
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


MAX_PROJECT_JSON_BYTES = 4_500_000
WEIGHT_QUANTIZATION_BITS = 12
WEIGHT_QUANTIZATION_MAX = (1 << (WEIGHT_QUANTIZATION_BITS - 1)) - 1


@dataclass
class Literal:
    value: str | int | float
    scratch_type: int


@dataclass
class Expression:
    opcode: str
    inputs: dict[str, object] = field(default_factory=dict)
    fields: dict[str, list[str | None]] = field(default_factory=dict)
    shadow: bool = False


@dataclass
class Substack:
    first_block: str | None


class BlockBuilder:
    """Build a Scratch block stack and its nested reporter blocks."""

    _used_ids: set[str] = set()

    def __init__(
        self,
        blocks: dict[str, dict],
        variables: dict[str, str],
        lists: dict[str, str],
        parent: str | None = None,
    ) -> None:
        self.blocks = blocks
        self.variables = variables
        self.lists = lists
        self.parent = parent
        self.first: str | None = None
        self.last: str | None = None

    @staticmethod
    def _id() -> str:
        # Compact opaque IDs keep the exported project below Scratch's JSON limit.
        while True:
            block_id = uuid.uuid4().hex[:10]
            if block_id not in BlockBuilder._used_ids:
                BlockBuilder._used_ids.add(block_id)
                return block_id

    def _input(self, value: object, parent: str) -> list:
        if isinstance(value, Literal):
            return [1, [value.scratch_type, str(value.value)]]
        if isinstance(value, Expression):
            return [1 if value.shadow else 2, self._expression(value, parent)]
        if isinstance(value, Substack):
            return [2, value.first_block] if value.first_block else [2, None]
        raise TypeError(f"Unsupported Scratch block input: {value!r}")

    def _expression(self, expression: Expression, parent: str) -> str:
        block_id = self._id()
        block = {
            "opcode": expression.opcode,
            "next": None,
            "parent": parent,
            "inputs": {},
            "fields": expression.fields.copy(),
            "shadow": expression.shadow,
            "topLevel": False,
        }
        self.blocks[block_id] = block
        for name, value in expression.inputs.items():
            block["inputs"][name] = self._input(value, block_id)
        return block_id

    def add(
        self,
        opcode: str,
        *,
        inputs: dict[str, object] | None = None,
        fields: dict[str, list[str | None]] | None = None,
        top_level: bool = False,
    ) -> str:
        block_id = self._id()
        block = {
            "opcode": opcode,
            "next": None,
            "parent": self.parent if self.last is None else self.last,
            "inputs": {},
            "fields": (fields or {}).copy(),
            "shadow": False,
            "topLevel": top_level,
        }
        if top_level:
            block["x"] = 20
            block["y"] = 20
        self.blocks[block_id] = block
        for name, value in (inputs or {}).items():
            block["inputs"][name] = self._input(value, block_id)
        if self.last is not None:
            self.blocks[self.last]["next"] = block_id
        elif self.first is None:
            self.first = block_id
        self.last = block_id
        return block_id

    def repeat(
        self, times: object, body: Callable[["BlockBuilder"], None]
    ) -> None:
        block_id = self.add("control_repeat", inputs={"TIMES": times})
        nested = BlockBuilder(
            self.blocks, self.variables, self.lists, parent=block_id
        )
        body(nested)
        self.blocks[block_id]["inputs"]["SUBSTACK"] = self._input(
            Substack(nested.first), block_id
        )

    def conditional(
        self,
        condition: object,
        body: Callable[["BlockBuilder"], None],
        else_body: Callable[["BlockBuilder"], None] | None = None,
    ) -> None:
        opcode = "control_if_else" if else_body else "control_if"
        block_id = self.add(opcode, inputs={"CONDITION": condition})
        nested = BlockBuilder(
            self.blocks, self.variables, self.lists, parent=block_id
        )
        body(nested)
        self.blocks[block_id]["inputs"]["SUBSTACK"] = self._input(
            Substack(nested.first), block_id
        )
        if else_body:
            alternate = BlockBuilder(
                self.blocks, self.variables, self.lists, parent=block_id
            )
            else_body(alternate)
            self.blocks[block_id]["inputs"]["SUBSTACK2"] = self._input(
                Substack(alternate.first), block_id
            )

    def forever(self, body: Callable[["BlockBuilder"], None]) -> None:
        block_id = self.add("control_forever")
        nested = BlockBuilder(
            self.blocks, self.variables, self.lists, parent=block_id
        )
        body(nested)
        self.blocks[block_id]["inputs"]["SUBSTACK"] = self._input(
            Substack(nested.first), block_id
        )

    def repeat_until(
        self, condition: object, body: Callable[["BlockBuilder"], None]
    ) -> None:
        block_id = self.add(
            "control_repeat_until", inputs={"CONDITION": condition}
        )
        nested = BlockBuilder(
            self.blocks, self.variables, self.lists, parent=block_id
        )
        body(nested)
        self.blocks[block_id]["inputs"]["SUBSTACK"] = self._input(
            Substack(nested.first), block_id
        )

    def set_variable(self, name: str, value: object) -> None:
        self.add(
            "data_setvariableto",
            inputs={"VALUE": value},
            fields={"VARIABLE": [name, self.variables[name]]},
        )

    def change_variable(self, name: str, value: object) -> None:
        self.add(
            "data_changevariableby",
            inputs={"VALUE": value},
            fields={"VARIABLE": [name, self.variables[name]]},
        )

    def delete_all(self, name: str) -> None:
        self.add(
            "data_deletealloflist",
            fields={"LIST": [name, self.lists[name]]},
        )

    def add_to_list(self, name: str, value: object) -> None:
        self.add(
            "data_addtolist",
            inputs={"ITEM": value},
            fields={"LIST": [name, self.lists[name]]},
        )

    def replace_list_item(self, name: str, index: object, value: object) -> None:
        self.add(
            "data_replaceitemoflist",
            inputs={"INDEX": index, "ITEM": value},
            fields={"LIST": [name, self.lists[name]]},
        )

    def delete_list_item(self, name: str, index: object) -> None:
        self.add(
            "data_deleteoflist",
            inputs={"INDEX": index},
            fields={"LIST": [name, self.lists[name]]},
        )

    def broadcast(self, name: str, broadcast_id: str) -> None:
        block_id = self.add("event_broadcast")
        self.blocks[block_id]["inputs"]["BROADCAST_INPUT"] = [
            1,
            [11, name, broadcast_id],
        ]

    def broadcast_and_wait(self, name: str, broadcast_id: str) -> None:
        block_id = self.add("event_broadcastandwait")
        self.blocks[block_id]["inputs"]["BROADCAST_INPUT"] = [
            1,
            [11, name, broadcast_id],
        ]


def number(value: int | float) -> Literal:
    return Literal(value, 4)


def text(value: str) -> Literal:
    return Literal(value, 10)


def variable(name: str, variables: dict[str, str]) -> Expression:
    return Expression(
        "data_variable", fields={"VARIABLE": [name, variables[name]]}
    )


def list_length(name: str, lists: dict[str, str]) -> Expression:
    return Expression("data_lengthoflist", fields={"LIST": [name, lists[name]]})


def list_item(
    name: str, index: object, lists: dict[str, str]
) -> Expression:
    return Expression(
        "data_itemoflist",
        inputs={"INDEX": index},
        fields={"LIST": [name, lists[name]]},
    )


def operator(opcode: str, left: object, right: object) -> Expression:
    return Expression(opcode, inputs={"NUM1": left, "NUM2": right})


def mathop(name: str, value: object) -> Expression:
    return Expression(
        "operator_mathop",
        inputs={"NUM": value},
        fields={"OPERATOR": [name, None]},
    )


def build_sprite(
    words: list[str], vectors: list[list[float]], generation_length: int
) -> dict:
    variable_names = [
        "Prompt",
        "Current word",
        "Character",
        "Output",
        "Current token",
        "Query token",
        "Position",
        "Dimension",
        "Candidate",
        "Score",
        "Best score",
        "Best token",
        "Total weight",
        "Value",
    ]
    list_names = [
        "Vocabulary",
        "Embedding weights",
        "History",
        "Scores",
        "Context",
    ]
    variables = {name: uuid.uuid4().hex for name in variable_names}
    lists = {name: uuid.uuid4().hex for name in list_names}
    blocks: dict[str, dict] = {}
    sprite_variables = {
        variables[name]: [name, 0] for name in variable_names
    }
    scratch_lists = {
        lists["Vocabulary"]: ["Vocabulary", words],
        lists["Embedding weights"]: [
            "Embedding weights",
            [round(value, 6) for vector in vectors for value in vector],
        ],
        lists["History"]: ["History", []],
        lists["Scores"]: ["Scores", []],
        lists["Context"]: ["Context", []],
    }

    b = BlockBuilder(blocks, variables, lists)
    b.add("event_whenflagclicked", top_level=True)
    b.delete_all("History")
    b.delete_all("Scores")
    b.delete_all("Context")
    b.set_variable("Output", text(""))
    b.add(
        "sensing_askandwait",
        inputs={"QUESTION": text("Type your prompt (up to 8 words):")},
    )
    b.set_variable("Prompt", Expression("sensing_answer"))
    b.set_variable("Current word", text(""))
    b.set_variable("Position", number(1))

    def save_current_word(body: BlockBuilder) -> None:
        def save_nonempty(inner: BlockBuilder) -> None:
            inner.set_variable(
                "Current token",
                Expression(
                    "data_itemnumoflist",
                    inputs={"ITEM": variable("Current word", variables)},
                    fields={"LIST": ["Vocabulary", lists["Vocabulary"]]},
                ),
            )

            def use_unknown(unknown: BlockBuilder) -> None:
                unknown.set_variable("Current token", number(1))

            inner.conditional(
                Expression(
                    "operator_lt",
                    inputs={
                        "OPERAND1": variable("Current token", variables),
                        "OPERAND2": number(1),
                    },
                ),
                use_unknown,
            )
            inner.add_to_list("History", variable("Current token", variables))

            def start_output(output: BlockBuilder) -> None:
                output.set_variable("Output", variable("Current word", variables))

            def append_output(output: BlockBuilder) -> None:
                output.set_variable(
                    "Output",
                    Expression(
                        "operator_join",
                        inputs={
                            "STRING1": variable("Output", variables),
                            "STRING2": Expression(
                                "operator_join",
                                inputs={
                                    "STRING1": text(" "),
                                    "STRING2": variable("Current word", variables),
                                },
                            ),
                        },
                    ),
                )

            inner.conditional(
                Expression(
                    "operator_equals",
                    inputs={
                        "OPERAND1": list_length("History", lists),
                        "OPERAND2": number(1),
                    },
                ),
                start_output,
            )
            inner.conditional(
                Expression(
                    "operator_gt",
                    inputs={
                        "OPERAND1": list_length("History", lists),
                        "OPERAND2": number(1),
                    },
                ),
                append_output,
            )

        body.conditional(
            Expression(
                "operator_not",
                inputs={
                    "OPERAND": Expression(
                        "operator_equals",
                        inputs={
                            "OPERAND1": variable("Current word", variables),
                            "OPERAND2": text(""),
                        },
                    )
                },
            ),
            save_nonempty,
        )
        body.set_variable("Current word", text(""))

    def scan_character(body: BlockBuilder) -> None:
        body.set_variable(
            "Character",
            Expression(
                "operator_letter_of",
                inputs={
                    "LETTER": variable("Position", variables),
                    "STRING": variable("Prompt", variables),
                },
            ),
        )

        def save_on_space(inner: BlockBuilder) -> None:
            save_current_word(inner)

        def append_character(inner: BlockBuilder) -> None:
            inner.set_variable(
                "Current word",
                Expression(
                    "operator_join",
                    inputs={
                        "STRING1": variable("Current word", variables),
                        "STRING2": variable("Character", variables),
                    },
                ),
            )

        delimiter = None
        for punctuation in (
            " ",
            ".",
            ",",
            "!",
            "?",
            ";",
            ":",
            "(",
            ")",
            "'",
            '"',
            "-",
        ):
            equals = Expression(
                "operator_equals",
                inputs={
                    "OPERAND1": variable("Character", variables),
                    "OPERAND2": text(punctuation),
                },
            )
            delimiter = (
                equals
                if delimiter is None
                else Expression(
                    "operator_or",
                    inputs={"OPERAND1": delimiter, "OPERAND2": equals},
                )
            )
        body.conditional(delimiter, save_on_space)
        body.conditional(
            Expression(
                "operator_not",
                inputs={"OPERAND": delimiter},
            ),
            append_character,
        )
        body.change_variable("Position", number(1))

    b.repeat_until(
        Expression(
            "operator_or",
            inputs={
                "OPERAND1": Expression(
                    "operator_gt",
                    inputs={
                        "OPERAND1": variable("Position", variables),
                        "OPERAND2": Expression(
                            "operator_length",
                            inputs={"STRING": variable("Prompt", variables)},
                        ),
                    },
                ),
                "OPERAND2": Expression(
                    "operator_gt",
                    inputs={
                        "OPERAND1": list_length("History", lists),
                        "OPERAND2": number(7),
                    },
                ),
            },
        ),
        scan_character,
    )
    save_current_word(b)

    def use_unknown_when_empty(body: BlockBuilder) -> None:
        body.add_to_list("History", number(1))
        body.set_variable("Output", text("<UNK>"))

    b.conditional(
        Expression(
            "operator_equals",
            inputs={
                "OPERAND1": list_length("History", lists),
                "OPERAND2": number(0),
            },
        ),
        use_unknown_when_empty,
    )

    inference_predecessor = b.last

    def score_history_item(body: BlockBuilder) -> None:
        body.set_variable("Score", number(0))
        body.set_variable("Dimension", number(1))

        def sum_query_key(body2: BlockBuilder) -> None:
            history_token = list_item(
                "History", variable("Position", variables), lists
            )
            key_index = operator(
                "operator_add",
                operator(
                    "operator_multiply",
                    operator(
                        "operator_subtract", history_token, number(1)
                    ),
                    number(len(vectors[0])),
                ),
                variable("Dimension", variables),
            )
            key_value = list_item("Embedding weights", key_index, lists)
            query_index = operator(
                "operator_add",
                operator(
                    "operator_multiply",
                    operator(
                        "operator_subtract",
                        variable("Query token", variables),
                        number(1),
                    ),
                    number(len(vectors[0])),
                ),
                variable("Dimension", variables),
            )
            query_value = list_item("Embedding weights", query_index, lists)
            body2.change_variable(
                "Score",
                operator("operator_multiply", query_value, key_value),
            )
            body2.change_variable("Dimension", number(1))

        body.repeat(number(len(vectors[0])), sum_query_key)
        body.set_variable(
            "Score",
            operator(
                "operator_divide",
                variable("Score", variables),
                mathop("sqrt", number(len(vectors[0]))),
            ),
        )
        body.add_to_list("Scores", mathop("e ^", variable("Score", variables)))
        body.change_variable("Position", number(1))

    b.set_variable(
        "Query token",
        list_item("History", list_length("History", lists), lists),
    )
    b.set_variable("Position", number(1))
    b.repeat(list_length("History", lists), score_history_item)

    b.set_variable("Total weight", number(0))
    b.set_variable("Position", number(1))

    def sum_attention_weights(body: BlockBuilder) -> None:
        body.change_variable(
            "Total weight",
            list_item("Scores", variable("Position", variables), lists),
        )
        body.change_variable("Position", number(1))

    b.repeat(list_length("Scores", lists), sum_attention_weights)

    def compute_context_dimension(body: BlockBuilder) -> None:
        body.set_variable("Value", number(0))
        body.set_variable("Position", number(1))

        def add_weighted_value(body2: BlockBuilder) -> None:
            history_index = operator(
                "operator_add",
                operator(
                    "operator_multiply",
                    operator(
                        "operator_subtract",
                        list_item(
                            "History", variable("Position", variables), lists
                        ),
                        number(1),
                    ),
                    number(len(vectors[0])),
                ),
                variable("Dimension", variables),
            )
            weighted_value = operator(
                "operator_multiply",
                operator(
                    "operator_divide",
                    list_item("Scores", variable("Position", variables), lists),
                    variable("Total weight", variables),
                ),
                list_item("Embedding weights", history_index, lists),
            )
            body2.change_variable("Value", weighted_value)
            body2.change_variable("Position", number(1))

        body.repeat(list_length("History", lists), add_weighted_value)
        body.add_to_list("Context", variable("Value", variables))
        body.change_variable("Dimension", number(1))

    b.set_variable("Dimension", number(1))
    b.repeat(number(len(vectors[0])), compute_context_dimension)

    b.set_variable("Best score", number(-1_000_000))
    b.set_variable("Best token", number(2))
    b.set_variable("Candidate", number(2))

    def score_candidate(body: BlockBuilder) -> None:
        body.set_variable("Score", number(0))
        body.set_variable("Dimension", number(1))

        def sum_candidate_score(body2: BlockBuilder) -> None:
            embedding_index = operator(
                "operator_add",
                operator(
                    "operator_multiply",
                    operator(
                        "operator_subtract",
                        variable("Candidate", variables),
                        number(1),
                    ),
                    number(len(vectors[0])),
                ),
                variable("Dimension", variables),
            )
            body2.change_variable(
                "Score",
                operator(
                    "operator_multiply",
                    list_item("Context", variable("Dimension", variables), lists),
                    list_item("Embedding weights", embedding_index, lists),
                ),
            )
            body2.change_variable("Dimension", number(1))

        body.repeat(number(len(vectors[0])), sum_candidate_score)

        def remember_candidate(body2: BlockBuilder) -> None:
            body2.set_variable("Best score", variable("Score", variables))
            body2.set_variable("Best token", variable("Candidate", variables))

        body.conditional(
            Expression(
                "operator_gt",
                inputs={
                    "OPERAND1": variable("Score", variables),
                    "OPERAND2": variable("Best score", variables),
                },
            ),
            remember_candidate,
        )
        body.change_variable("Candidate", number(1))

    b.repeat(number(len(words) - 1), score_candidate)
    b.add_to_list("History", variable("Best token", variables))
    b.set_variable(
        "Output",
        Expression(
            "operator_join",
            inputs={
                "STRING1": variable("Output", variables),
                "STRING2": Expression(
                    "operator_join",
                    inputs={
                        "STRING1": text(" "),
                        "STRING2": list_item(
                            "Vocabulary",
                            variable("Best token", variables),
                            lists,
                        ),
                    },
                ),
            },
        ),
    )
    inference_first = blocks[inference_predecessor]["next"]
    inference_last = b.last
    repeat_id = uuid.uuid4().hex
    blocks[repeat_id] = {
        "opcode": "control_repeat",
        "next": None,
        "parent": inference_predecessor,
        "inputs": {
            "TIMES": [1, [4, str(generation_length)]],
            "SUBSTACK": [2, inference_first],
        },
        "fields": {},
        "shadow": False,
        "topLevel": False,
    }
    blocks[inference_predecessor]["next"] = repeat_id
    blocks[inference_first]["parent"] = repeat_id
    say_id = b.add(
        "looks_say", inputs={"MESSAGE": variable("Output", variables)}
    )
    blocks[inference_last]["next"] = None
    blocks[say_id]["parent"] = repeat_id
    blocks[repeat_id]["next"] = say_id

    costume = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48">'
        '<circle cx="24" cy="24" r="20" fill="#4c97ff"/></svg>'
    )
    costume_id = hashlib.md5(costume.encode("utf-8")).hexdigest()
    return {
        "isStage": False,
        "name": "Tiny Attention Demo",
        "variables": sprite_variables,
        "lists": scratch_lists,
        "broadcasts": {},
        "blocks": blocks,
        "comments": {},
        "currentCostume": 0,
        "costumes": [
            {
                "name": "costume1",
                "bitmapResolution": 1,
                "dataFormat": "svg",
                "assetId": costume_id,
                "md5ext": f"{costume_id}.svg",
                "rotationCenterX": 24,
                "rotationCenterY": 24,
            }
        ],
        "sounds": [],
        "volume": 100,
        "layerOrder": 1,
        "visible": True,
        "x": 0,
        "y": 0,
        "size": 100,
        "direction": 90,
        "draggable": False,
        "rotationStyle": "all around",
    }


def load_checkpoint(
    checkpoint_path: Path, vocab_path: Path, max_tokens: int, dimensions: int
) -> tuple[list[str], list[list[float]]]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to read the .pt checkpoint. Install it in the "
            "Python environment running this script."
        ) from exc

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
    except TypeError as exc:
        raise RuntimeError(
            "This exporter requires a PyTorch version supporting "
            "torch.load(..., weights_only=True). Upgrade PyTorch and retry."
        ) from exc
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("model"), dict
    ):
        raise ValueError(
            "Expected the TinyGPT training checkpoint with a 'model' state_dict."
        )

    weights = checkpoint["model"].get("token_embedding.weight")
    if weights is None or getattr(weights, "ndim", None) != 2:
        raise ValueError("Checkpoint is missing a 2-D token_embedding.weight.")
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Vocabulary file not found: {vocab_path}")
    with vocab_path.open(encoding="utf-8") as vocab_file:
        word_to_id = json.load(vocab_file)
    if not isinstance(word_to_id, dict):
        raise ValueError("Vocabulary JSON must contain a word-to-ID object.")

    id_to_word: dict[int, str] = {}
    for word, token_id in word_to_id.items():
        if not isinstance(word, str) or not isinstance(token_id, int):
            raise ValueError("Vocabulary entries must map strings to integer IDs.")
        if token_id in id_to_word:
            raise ValueError(f"Vocabulary repeats token ID {token_id}.")
        id_to_word[token_id] = word
    ordered = [
        (token_id, id_to_word[token_id])
        for token_id in sorted(id_to_word)
        if token_id != 0
    ][:max_tokens]
    if len(ordered) < 2 or ordered[0][1] != "<UNK>":
        raise ValueError("Vocabulary must contain <UNK> with token ID 1.")
    if max(token_id for token_id, _ in ordered) >= weights.shape[0]:
        raise ValueError(
            "Vocabulary token IDs exceed the checkpoint embedding table."
        )
    if dimensions > weights.shape[1]:
        raise ValueError(
            f"Requested {dimensions} dimensions, but the checkpoint only has "
            f"{weights.shape[1]}."
        )

    rows = weights[[token_id for token_id, _ in ordered], :dimensions]
    vectors = rows.detach().to(dtype=torch.float32).tolist()
    if any(not math.isfinite(value) for vector in vectors for value in vector):
        raise ValueError("Checkpoint embeddings contain non-finite values.")
    return [word for _, word in ordered], vectors


def project_checkpoint_weights(
    checkpoint_path: Path,
    vocab_path: Path,
    vocab_limit: int,
    dimensions: int,
    feedforward: int,
    context_length: int,
    dataset_path: Path | None = None,
) -> tuple[list[str], dict[str, list[float]], int, int]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install PyTorch to read the checkpoint.") from exc

    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    state = checkpoint.get("model") if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict):
        raise ValueError("Checkpoint must contain a model state_dict.")

    id_to_word, selected_ids = select_vocabulary(
        vocab_path, vocab_limit, dataset_path
    )

    token_embedding = state["token_embedding.weight"]
    original_vocab, original_dimensions = token_embedding.shape
    if dimensions % 8 or dimensions > original_dimensions:
        raise ValueError("Reduced width must be a multiple of 8 up to 256.")
    if feedforward > state["blocks.0.ffn.net.0.weight"].shape[0]:
        raise ValueError("Reduced feed-forward width exceeds the checkpoint.")
    if context_length > state["position_embedding.weight"].shape[0]:
        raise ValueError("Context length exceeds the checkpoint.")
    if max(selected_ids) >= original_vocab:
        raise ValueError("Vocabulary IDs exceed the checkpoint embedding table.")

    heads = 8
    original_head_width = original_dimensions // heads
    reduced_head_width = dimensions // heads
    channels = [
        head * original_head_width + offset
        for head in range(heads)
        for offset in range(reduced_head_width)
    ]
    hidden_scores = torch.zeros(
        state["blocks.0.ffn.net.0.weight"].shape[0], dtype=torch.float32
    )
    for layer in range(8):
        prefix = f"blocks.{layer}.ffn.net."
        incoming = state[prefix + "0.weight"].to(dtype=torch.float32).square()
        outgoing = state[prefix + "2.weight"].to(dtype=torch.float32).square()
        incoming_score = incoming.mean(dim=1)
        outgoing_score = outgoing.mean(dim=0)
        hidden_scores += incoming_score / incoming_score.mean()
        hidden_scores += outgoing_score / outgoing_score.mean()
    hidden = sorted(
        sorted(
            range(len(hidden_scores)),
            key=lambda index: float(hidden_scores[index]),
            reverse=True,
        )[:feedforward]
    )

    def as_list(tensor: object) -> list[float]:
        values = tensor.detach().to(dtype=torch.float32).reshape(-1).tolist()
        if any(not math.isfinite(value) for value in values):
            raise ValueError("Checkpoint contains non-finite weights.")
        return values

    weights: dict[str, list[float]] = {
        "embedding": as_list(token_embedding[selected_ids][:, channels]),
        "position": as_list(
            state["position_embedding.weight"][:context_length][:, channels]
        ),
        "final_norm_weight": as_list(state["ln_final.weight"][channels]),
        "final_norm_bias": as_list(state["ln_final.bias"][channels]),
    }
    for layer in range(8):
        prefix = f"blocks.{layer}."
        qkv_rows = (
            channels
            + [original_dimensions + index for index in channels]
            + [2 * original_dimensions + index for index in channels]
        )
        weights.update(
            {
                f"layer{layer}_ln1_weight": as_list(
                    state[prefix + "ln1.weight"][channels]
                ),
                f"layer{layer}_ln1_bias": as_list(
                    state[prefix + "ln1.bias"][channels]
                ),
                f"layer{layer}_qkv_weight": as_list(
                    state[prefix + "attention.qkv.weight"][qkv_rows][:, channels]
                ),
                f"layer{layer}_qkv_bias": as_list(
                    state[prefix + "attention.qkv.bias"][qkv_rows]
                ),
                f"layer{layer}_proj_weight": as_list(
                    state[prefix + "attention.proj.weight"][channels][:, channels]
                ),
                f"layer{layer}_proj_bias": as_list(
                    state[prefix + "attention.proj.bias"][channels]
                ),
                f"layer{layer}_ln2_weight": as_list(
                    state[prefix + "ln2.weight"][channels]
                ),
                f"layer{layer}_ln2_bias": as_list(
                    state[prefix + "ln2.bias"][channels]
                ),
                f"layer{layer}_ff1_weight": as_list(
                    state[prefix + "ffn.net.0.weight"][hidden][:, channels]
                ),
                f"layer{layer}_ff1_bias": as_list(
                    state[prefix + "ffn.net.0.bias"][hidden]
                ),
                f"layer{layer}_ff2_weight": as_list(
                    state[prefix + "ffn.net.2.weight"][channels][:, hidden]
                ),
                f"layer{layer}_ff2_bias": as_list(
                    state[prefix + "ffn.net.2.bias"][channels]
                ),
            }
        )

    return [id_to_word[token_id] for token_id in selected_ids], weights, heads, 8


def select_vocabulary(
    vocab_path: Path,
    vocab_limit: int,
    dataset_path: Path | None = None,
) -> tuple[dict[int, str], list[int]]:
    with vocab_path.open(encoding="utf-8") as vocab_file:
        vocab = json.load(vocab_file)
    if not isinstance(vocab, dict):
        raise ValueError("Vocabulary JSON must be a word-to-ID object.")

    id_to_word: dict[int, str] = {}
    for word, token_id in vocab.items():
        if not isinstance(word, str) or not isinstance(token_id, int):
            raise ValueError("Vocabulary entries must map strings to integer IDs.")
        if token_id in id_to_word:
            raise ValueError(f"Vocabulary repeats token ID {token_id}.")
        id_to_word[token_id] = word
    if id_to_word.get(0) != "<PAD>" or id_to_word.get(1) != "<UNK>":
        raise ValueError("Vocabulary must map <PAD> to ID 0 and <UNK> to ID 1.")
    if vocab_limit < 3:
        raise ValueError("Vocabulary limit must include PAD, UNK, and one word.")

    regular_tokens = [
        (token_id, word)
        for token_id, word in id_to_word.items()
        if token_id > 1
    ]
    if dataset_path is not None:
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
        text = dataset_path.read_text(encoding="utf-8")
        frequencies = Counter(re.findall(r"\b\w+\b", text.lower()))
        regular_tokens.sort(
            key=lambda entry: (-frequencies.get(entry[1], 0), entry[0])
        )
    else:
        regular_tokens.sort()

    selected_ids = [0, 1] + [
        token_id for token_id, _ in regular_tokens[: vocab_limit - 2]
    ]
    return id_to_word, selected_ids


def build_full_sprite(
    words: list[str],
    weights: dict[str, list[float]],
    generation_length: int,
    temperature: float,
    dimensions: int,
    feedforward: int,
    context_length: int,
    heads: int,
    layer_count: int,
    thinking_broadcast_id: str,
    response_broadcast_id: str,
    clear_text_broadcast_id: str,
    draw_word_broadcast_id: str,
    submit_prompt_broadcast_id: str,
    first_token_broadcast_id: str,
    token_started_broadcast_id: str,
    shared_input_variables: dict[str, str],
    shared_variables: dict[str, str],
    shared_lists: dict[str, str],
) -> dict:
    weight_scales: dict[str, float] = {}
    for name, values in weights.items():
        max_abs = max((abs(value) for value in values), default=0.0)
        scale = max_abs / WEIGHT_QUANTIZATION_MAX if max_abs else 1.0
        weight_scales[name] = scale
        weights[name] = [round(value / scale) for value in values]
    variables_names = [
        "Prompt",
        "Current word",
        "Character",
        "Output",
        "Current token",
        "Position",
        "Token position",
        "Dimension",
        "Row",
        "Column",
        "Inner",
        "Accumulator",
        "Mean",
        "Variance",
        "Standard deviation",
        "Temporary value",
        "Temporary weight",
        "Total weight",
        "Head",
        "Key position",
        "Key count",
        "Candidate",
        "Best score",
        "Best token",
        "Next token",
        "Random threshold",
        "Cumulative weight",
        "Has Generated Token",
    ]
    activation_names = [
        "History",
        "Hidden",
        "Norm1",
        "QKV",
        "Scores",
        "Attended",
        "Projected",
        "Hidden2",
        "Norm2",
        "FF1",
        "FF2",
        "Logits",
    ]
    variables = {name: uuid.uuid4().hex for name in variables_names}
    variables.update(shared_variables)
    variables.update(shared_input_variables)
    lists = {name: uuid.uuid4().hex for name in activation_names}
    lists["Vocabulary"] = uuid.uuid4().hex
    lists.update(shared_lists)
    cache_lists = {
        layer: f"QKV Cache {layer + 1}" for layer in range(layer_count)
    }
    for cache_name in cache_lists.values():
        lists[cache_name] = uuid.uuid4().hex
    weight_shards: dict[str, list[tuple[str, int, int]]] = {}
    for key, values in weights.items():
        shards = []
        for start in range(0, len(values), 200_000):
            shard_key = f"{key}_{start // 200_000}"
            lists[shard_key] = uuid.uuid4().hex
            shards.append((shard_key, start, min(200_000, len(values) - start)))
        weight_shards[key] = shards
    blocks: dict[str, dict] = {}
    scratch_variables = {
        variables[name]: [name, 0] for name in variables_names
    }
    scratch_lists: dict[str, list] = {
        lists[name]: [name, []] for name in activation_names
    }
    scratch_lists[lists["Vocabulary"]] = ["Vocabulary", words]
    for cache_name in cache_lists.values():
        scratch_lists[lists[cache_name]] = [cache_name, []]
    for key, values in weights.items():
        for part, (shard_key, start, size) in enumerate(weight_shards[key]):
            label = key.replace("_", " ")
            if len(weight_shards[key]) > 1:
                label = f"{label} {part + 1}"
            scratch_lists[lists[shard_key]] = [
                label[:40],
                [int(value) for value in values[start : start + size]],
            ]
    builder = BlockBuilder(blocks, variables, lists)

    def v(name: str) -> Expression:
        return variable(name, variables)

    def compare(opcode: str, left: object, right: object) -> Expression:
        return Expression(opcode, inputs={"OPERAND1": left, "OPERAND2": right})

    def item(name: str, index: object) -> Expression:
        return list_item(name, index, lists)

    def w(name: str, index: object) -> Expression:
        shard_key = weight_shards[name][0][0]
        return multiply(
            list_item(shard_key, index, lists),
            number(round(weight_scales[name], 12)),
        )

    def matrix_weight(
        body: BlockBuilder, key: str, index: object
    ) -> object:
        shards = weight_shards[key]
        if len(shards) == 1:
            return w(key, index)
        body.set_variable("Temporary weight", number(0))
        for shard_key, start, size in shards:
            lower_bound = (
                number(1)
                if start == 0
                else Expression(
                    "operator_gt",
                    inputs={
                        "OPERAND1": index,
                        "OPERAND2": number(start),
                    },
                )
            )
            upper_bound = Expression(
                "operator_not",
                inputs={
                    "OPERAND": Expression(
                        "operator_gt",
                        inputs={
                            "OPERAND1": index,
                            "OPERAND2": number(start + size),
                        },
                    )
                },
            )
            condition = (
                upper_bound
                if start == 0
                else Expression(
                    "operator_and",
                    inputs={
                        "OPERAND1": lower_bound,
                        "OPERAND2": upper_bound,
                    },
                )
            )

            def load_shard(inner: BlockBuilder) -> None:
                inner.set_variable(
                    "Temporary weight",
                    list_item(shard_key, subtract(index, number(start)), lists),
                )

            body.conditional(condition, load_shard)
        return multiply(
            v("Temporary weight"),
            number(round(weight_scales[key], 12)),
        )

    def add(left: object, right: object) -> Expression:
        return operator("operator_add", left, right)

    def subtract(left: object, right: object) -> Expression:
        return operator("operator_subtract", left, right)

    def multiply(left: object, right: object) -> Expression:
        return operator("operator_multiply", left, right)

    def divide(left: object, right: object) -> Expression:
        return operator("operator_divide", left, right)

    def make_index(row: object, width: int, column: object) -> Expression:
        return add(multiply(subtract(row, number(1)), number(width)), column)

    def incremental_condition() -> Expression:
        # Rebuild once the context fills, because the model then rebases positions.
        return Expression(
            "operator_and",
            inputs={
                "OPERAND1": compare(
                    "operator_equals", v("Has Generated Token"), number(1)
                ),
                "OPERAND2": compare(
                    "operator_lt",
                    list_length("History", lists),
                    number(context_length),
                ),
            },
        )

    def weight_name(layer: int, suffix: str) -> str:
        return f"layer{layer}_{suffix}"

    def matrix_multiply(
        body: BlockBuilder,
        input_name: str,
        output_name: str,
        matrix_key: str,
        bias_key: str,
        output_width: int,
        input_width: int,
    ) -> None:
        body.delete_all(output_name)
        body.set_variable("Token position", number(1))

        def process_token(token_body: BlockBuilder) -> None:
            token_body.set_variable("Row", number(1))

            def process_row(row_body: BlockBuilder) -> None:
                row_body.set_variable(
                    "Accumulator", w(bias_key, v("Row"))
                )
                row_body.set_variable("Inner", number(1))

                def accumulate(inner_body: BlockBuilder) -> None:
                    input_index = make_index(
                        v("Token position"), input_width, v("Inner")
                    )
                    matrix_index = make_index(
                        v("Row"), input_width, v("Inner")
                    )
                    matrix_value = matrix_weight(
                        inner_body, matrix_key, matrix_index
                    )
                    inner_body.change_variable(
                        "Accumulator",
                        multiply(
                            item(input_name, input_index),
                            matrix_value,
                        ),
                    )
                    inner_body.change_variable("Inner", number(1))

                row_body.repeat(number(input_width), accumulate)
                row_body.add_to_list(output_name, v("Accumulator"))
                row_body.change_variable("Row", number(1))

            token_body.repeat(number(output_width), process_row)
            token_body.change_variable("Token position", number(1))

        body.conditional(
            incremental_condition(),
            lambda incremental: incremental.repeat(number(1), process_token),
            else_body=lambda full: full.repeat(
                list_length("History", lists), process_token
            ),
        )

    def layer_norm(
        body: BlockBuilder,
        input_name: str,
        output_name: str,
        gamma_key: str,
        beta_key: str,
        last_only: bool = False,
    ) -> None:
        body.delete_all(output_name)
        body.set_variable("Token position", number(1))

        def normalize_token(token_body: BlockBuilder) -> None:
            token_body.set_variable("Mean", number(0))
            token_body.set_variable("Dimension", number(1))

            def sum_values(inner: BlockBuilder) -> None:
                input_index = make_index(
                    v("Token position"), dimensions, v("Dimension")
                )
                inner.change_variable("Mean", item(input_name, input_index))
                inner.change_variable("Dimension", number(1))

            token_body.repeat(number(dimensions), sum_values)
            token_body.set_variable(
                "Mean", divide(v("Mean"), number(dimensions))
            )
            token_body.set_variable("Variance", number(0))
            token_body.set_variable("Dimension", number(1))

            def sum_variance(inner: BlockBuilder) -> None:
                input_index = make_index(
                    v("Token position"), dimensions, v("Dimension")
                )
                inner.set_variable(
                    "Temporary value",
                    subtract(item(input_name, input_index), v("Mean")),
                )
                inner.change_variable(
                    "Variance",
                    multiply(v("Temporary value"), v("Temporary value")),
                )
                inner.change_variable("Dimension", number(1))

            token_body.repeat(number(dimensions), sum_variance)
            token_body.set_variable(
                "Standard deviation",
                mathop(
                    "sqrt",
                    add(
                        divide(v("Variance"), number(dimensions)),
                        number(0.00001),
                    ),
                ),
            )
            token_body.set_variable("Dimension", number(1))

            def normalize_dimension(inner: BlockBuilder) -> None:
                input_index = make_index(
                    v("Token position"), dimensions, v("Dimension")
                )
                normalized = divide(
                    subtract(item(input_name, input_index), v("Mean")),
                    v("Standard deviation"),
                )
                inner.add_to_list(
                    output_name,
                    add(
                        multiply(normalized, w(gamma_key, v("Dimension"))),
                        w(beta_key, v("Dimension")),
                    ),
                )
                inner.change_variable("Dimension", number(1))

            token_body.repeat(number(dimensions), normalize_dimension)
            if not last_only:
                token_body.change_variable("Token position", number(1))

        if last_only:
            body.conditional(
                incremental_condition(),
                lambda incremental: incremental.set_variable(
                    "Token position", number(1)
                ),
                else_body=lambda full: full.set_variable(
                    "Token position", list_length("History", lists)
                ),
            )
            body.repeat(number(1), normalize_token)
        else:
            body.conditional(
                incremental_condition(),
                lambda incremental: incremental.repeat(
                    number(1), normalize_token
                ),
                else_body=lambda full: full.repeat(
                    list_length("History", lists), normalize_token
                ),
            )

    def residual(
        body: BlockBuilder, left_name: str, right_name: str, output_name: str
    ) -> None:
        body.delete_all(output_name)
        body.set_variable("Position", number(1))

        def add_residual(inner: BlockBuilder) -> None:
            inner.add_to_list(
                output_name,
                add(
                    item(left_name, v("Position")),
                    item(right_name, v("Position")),
                ),
            )
            inner.change_variable("Position", number(1))

        body.repeat(list_length(left_name, lists), add_residual)

    def append_qkv_cache(body: BlockBuilder, layer: int) -> None:
        cache_name = cache_lists[layer]
        body.set_variable("Position", number(1))

        def cache_qkv_value(inner: BlockBuilder) -> None:
            inner.add_to_list(cache_name, item("QKV", v("Position")))
            inner.change_variable("Position", number(1))

        body.repeat(list_length("QKV", lists), cache_qkv_value)

    def attention(body: BlockBuilder, layer: int) -> None:
        qkv_key = weight_name(layer, "qkv_weight")
        qkv_bias = weight_name(layer, "qkv_bias")
        qkv_cache = cache_lists[layer]
        matrix_multiply(
            body,
            "Norm1",
            "QKV",
            qkv_key,
            qkv_bias,
            dimensions * 3,
            dimensions,
        )
        append_qkv_cache(body, layer)
        body.delete_all("Attended")
        body.set_variable("Token position", number(1))
        head_width = dimensions // heads

        def attend_token(token_body: BlockBuilder) -> None:
            token_body.set_variable("Head", number(1))

            def attend_head(head_body: BlockBuilder) -> None:
                head_body.delete_all("Scores")
                head_body.set_variable("Total weight", number(0))
                head_body.set_variable("Best score", number(-1_000_000))
                head_body.set_variable("Key position", number(1))
                head_body.conditional(
                    incremental_condition(),
                    lambda incremental: incremental.set_variable(
                        "Key count", list_length("History", lists)
                    ),
                    else_body=lambda full: full.set_variable(
                        "Key count", v("Token position")
                    ),
                )

                def score_key(key_body: BlockBuilder) -> None:
                    key_body.set_variable("Accumulator", number(0))
                    key_body.set_variable("Dimension", number(1))

                    def dot_product(dot: BlockBuilder) -> None:
                        head_offset = multiply(
                            subtract(v("Head"), number(1)),
                            number(head_width),
                        )
                        query_index = add(
                            multiply(
                                subtract(v("Token position"), number(1)),
                                number(3 * dimensions),
                            ),
                            add(
                                head_offset,
                                v("Dimension"),
                            ),
                        )
                        key_index = add(
                            multiply(
                                subtract(v("Key position"), number(1)),
                                number(3 * dimensions),
                            ),
                            add(
                                number(dimensions),
                                add(head_offset, v("Dimension")),
                            ),
                        )
                        dot.change_variable(
                            "Accumulator",
                            multiply(
                                item("QKV", query_index),
                                item(qkv_cache, key_index),
                            ),
                        )
                        dot.change_variable("Dimension", number(1))

                    key_body.repeat(number(head_width), dot_product)
                    key_body.set_variable(
                        "Temporary value",
                        divide(
                            v("Accumulator"),
                            mathop("sqrt", number(head_width)),
                        ),
                    )
                    key_body.add_to_list("Scores", v("Temporary value"))
                    key_body.conditional(
                        compare(
                            "operator_gt",
                            v("Temporary value"),
                            v("Best score"),
                        ),
                        lambda best: best.set_variable(
                            "Best score", v("Temporary value")
                        ),
                    )
                    key_body.change_variable("Key position", number(1))

                head_body.repeat(v("Key count"), score_key)
                head_body.set_variable("Key position", number(1))

                def normalize_attention_score(
                    score_body: BlockBuilder,
                ) -> None:
                    score_body.set_variable(
                        "Temporary value",
                        mathop(
                            "e ^",
                            subtract(
                                item("Scores", v("Key position")),
                                v("Best score"),
                            ),
                        ),
                    )
                    score_body.replace_list_item(
                        "Scores", v("Key position"), v("Temporary value")
                    )
                    score_body.change_variable(
                        "Total weight", v("Temporary value")
                    )
                    score_body.change_variable("Key position", number(1))

                head_body.repeat(
                    list_length("Scores", lists), normalize_attention_score
                )
                head_body.set_variable("Dimension", number(1))

                def compute_head_dimension(dim_body: BlockBuilder) -> None:
                    dim_body.set_variable("Accumulator", number(0))
                    dim_body.set_variable("Key position", number(1))

                    def accumulate_value(value_body: BlockBuilder) -> None:
                        value_index = add(
                            multiply(
                                subtract(v("Key position"), number(1)),
                                number(3 * dimensions),
                            ),
                            add(
                                number(2 * dimensions),
                                add(
                                    multiply(
                                        subtract(v("Head"), number(1)),
                                        number(head_width),
                                    ),
                                    v("Dimension"),
                                ),
                            ),
                        )
                        value_body.change_variable(
                            "Accumulator",
                            multiply(
                                divide(
                                    item("Scores", v("Key position")),
                                    v("Total weight"),
                                ),
                                item(qkv_cache, value_index),
                            ),
                        )
                        value_body.change_variable("Key position", number(1))

                    dim_body.repeat(v("Key count"), accumulate_value)
                    dim_body.add_to_list("Attended", v("Accumulator"))
                    dim_body.change_variable("Dimension", number(1))

                head_body.repeat(number(head_width), compute_head_dimension)
                head_body.change_variable("Head", number(1))

            token_body.repeat(number(heads), attend_head)
            token_body.change_variable("Token position", number(1))

        body.conditional(
            incremental_condition(),
            lambda incremental: incremental.repeat(number(1), attend_token),
            else_body=lambda full: full.repeat(
                list_length("History", lists), attend_token
            ),
        )

        matrix_multiply(
            body,
            "Attended",
            "Projected",
            weight_name(layer, "proj_weight"),
            weight_name(layer, "proj_bias"),
            dimensions,
            dimensions,
        )

    builder.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": ["Submit Prompt", submit_prompt_broadcast_id]
        },
        top_level=True,
    )
    builder.broadcast("Clear Text", clear_text_broadcast_id)
    builder.set_variable("Text Cursor X", number(-156))
    builder.set_variable("Text Cursor Y", number(100))
    builder.set_variable("Loader Active", number(0))
    for list_name in activation_names:
        builder.delete_all(list_name)
    builder.set_variable("Output", text(""))
    builder.set_variable("Prompt", v("Composer Text"))
    builder.set_variable("Has Generated Token", number(0))
    builder.set_variable("Current word", text(""))
    builder.set_variable("Position", number(1))

    def save_word(body: BlockBuilder) -> None:
        def save_nonempty(inner: BlockBuilder) -> None:
            inner.set_variable(
                "Current token",
                Expression(
                    "data_itemnumoflist",
                    inputs={"ITEM": v("Current word")},
                    fields={"LIST": ["Vocabulary", lists["Vocabulary"]]},
                ),
            )

            inner.conditional(
                Expression(
                    "operator_lt",
                    inputs={
                        "OPERAND1": v("Current token"),
                        "OPERAND2": number(1),
                    },
                ),
                lambda unknown: unknown.set_variable(
                    "Current token", number(2)
                ),
            )
            inner.add_to_list("History", v("Current token"))
            inner.set_variable("Text Token Index", v("Current token"))

            def start_output(output: BlockBuilder) -> None:
                output.set_variable("Output", v("Current word"))

            def append_output(output: BlockBuilder) -> None:
                output.set_variable(
                    "Output",
                    Expression(
                        "operator_join",
                        inputs={
                            "STRING1": v("Output"),
                            "STRING2": Expression(
                                "operator_join",
                                inputs={
                                    "STRING1": text(" "),
                                    "STRING2": v("Current word"),
                                },
                            ),
                        },
                    ),
                )

            inner.conditional(
                Expression(
                    "operator_equals",
                    inputs={
                        "OPERAND1": list_length("History", lists),
                        "OPERAND2": number(1),
                    },
                ),
                start_output,
            )
            inner.conditional(
                Expression(
                    "operator_gt",
                    inputs={
                        "OPERAND1": list_length("History", lists),
                        "OPERAND2": number(1),
                    },
                ),
                append_output,
            )

        body.conditional(
            Expression(
                "operator_not",
                inputs={
                    "OPERAND": Expression(
                        "operator_equals",
                        inputs={
                            "OPERAND1": v("Current word"),
                            "OPERAND2": text(""),
                        },
                    )
                },
            ),
            save_nonempty,
        )
        body.set_variable("Current word", text(""))

    def scan_prompt(body: BlockBuilder) -> None:
        body.set_variable(
            "Character",
            Expression(
                "operator_letter_of",
                inputs={
                    "LETTER": v("Position"),
                    "STRING": v("Prompt"),
                },
            ),
        )
        delimiters: object | None = None
        for punctuation in (" ", ".", ",", "!", "?", ";", ":", "'", '"', "-"):
            equals = Expression(
                "operator_equals",
                inputs={
                    "OPERAND1": v("Character"),
                    "OPERAND2": text(punctuation),
                },
            )
            delimiters = (
                equals
                if delimiters is None
                else Expression(
                    "operator_or",
                    inputs={"OPERAND1": delimiters, "OPERAND2": equals},
                )
            )

        def on_delimiter(inner: BlockBuilder) -> None:
            save_word(inner)

        def on_character(inner: BlockBuilder) -> None:
            inner.set_variable(
                "Current word",
                Expression(
                    "operator_join",
                    inputs={
                        "STRING1": v("Current word"),
                        "STRING2": v("Character"),
                    },
                ),
            )

        body.conditional(delimiters, on_delimiter)
        body.conditional(
            Expression("operator_not", inputs={"OPERAND": delimiters}),
            on_character,
        )
        body.change_variable("Position", number(1))

    builder.repeat_until(
        Expression(
            "operator_or",
            inputs={
                "OPERAND1": Expression(
                    "operator_gt",
                    inputs={
                        "OPERAND1": v("Position"),
                        "OPERAND2": Expression(
                            "operator_length",
                            inputs={"STRING": v("Prompt")},
                        ),
                    },
                ),
                "OPERAND2": Expression(
                    "operator_not",
                    inputs={
                        "OPERAND": Expression(
                            "operator_lt",
                            inputs={
                                "OPERAND1": list_length("History", lists),
                                "OPERAND2": number(context_length),
                            },
                        )
                    },
                ),
            },
        ),
        scan_prompt,
    )
    save_word(builder)
    builder.set_variable("Position", number(1))

    def use_unknown_if_empty(body: BlockBuilder) -> None:
        body.add_to_list("History", number(1))

    builder.conditional(
        Expression(
            "operator_equals",
            inputs={
                "OPERAND1": list_length("History", lists),
                "OPERAND2": number(0),
            },
        ),
        use_unknown_if_empty,
    )

    builder.set_variable("Is Generating", number(1))
    builder.broadcast("Thinking", thinking_broadcast_id)

    def generate_token(body: BlockBuilder) -> None:
        def begin_token_loader(inner: BlockBuilder) -> None:
            inner.broadcast("Token Started", token_started_broadcast_id)
            inner.set_variable("Loader Active", number(1))

        body.conditional(
            compare("operator_equals", v("Has Generated Token"), number(1)),
            begin_token_loader,
        )

        def clear_attention_cache(inner: BlockBuilder) -> None:
            for cache_name in cache_lists.values():
                inner.delete_all(cache_name)

        body.conditional(
            Expression(
                "operator_not",
                inputs={"OPERAND": incremental_condition()},
            ),
            clear_attention_cache,
        )
        body.delete_all("Hidden")
        body.set_variable("Token position", number(1))

        def embed_token(token_body: BlockBuilder) -> None:
            token_body.set_variable("Dimension", number(1))

            def embed_dimension(dim_body: BlockBuilder) -> None:
                token_index = make_index(
                    item("History", v("Token position")),
                    dimensions,
                    v("Dimension"),
                )
                position_index = make_index(
                    v("Token position"), dimensions, v("Dimension")
                )
                dim_body.add_to_list(
                    "Hidden",
                    add(
                        w("embedding", token_index),
                        w("position", position_index),
                    ),
                )
                dim_body.change_variable("Dimension", number(1))

            token_body.repeat(number(dimensions), embed_dimension)
            token_body.change_variable("Token position", number(1))

        def embed_incremental_token(incremental: BlockBuilder) -> None:
            incremental.set_variable(
                "Token position", list_length("History", lists)
            )
            incremental.repeat(number(1), embed_token)

        body.conditional(
            incremental_condition(),
            embed_incremental_token,
            else_body=lambda full: full.repeat(
                list_length("History", lists), embed_token
            ),
        )

        for layer in range(layer_count):
            norm1 = weight_name(layer, "ln1_weight")
            norm1b = weight_name(layer, "ln1_bias")
            qkv = weight_name(layer, "qkv_weight")
            qkvb = weight_name(layer, "qkv_bias")
            proj = weight_name(layer, "proj_weight")
            projb = weight_name(layer, "proj_bias")
            norm2 = weight_name(layer, "ln2_weight")
            norm2b = weight_name(layer, "ln2_bias")
            ff1 = weight_name(layer, "ff1_weight")
            ff1b = weight_name(layer, "ff1_bias")
            ff2 = weight_name(layer, "ff2_weight")
            ff2b = weight_name(layer, "ff2_bias")
            layer_norm(body, "Hidden", "Norm1", norm1, norm1b)
            attention(body, layer)
            residual(body, "Hidden", "Projected", "Hidden2")
            layer_norm(body, "Hidden2", "Norm2", norm2, norm2b)
            matrix_multiply(body, "Norm2", "FF1", ff1, ff1b, feedforward, dimensions)

            body.set_variable("Position", number(1))

            def apply_gelu(inner: BlockBuilder) -> None:
                inner.set_variable(
                    "Temporary value", item("FF1", v("Position"))
                )
                inner.replace_list_item(
                    "FF1",
                    v("Position"),
                    divide(
                        v("Temporary value"),
                        add(
                            number(1),
                            mathop(
                                "e ^",
                                multiply(
                                    number(-1.702), v("Temporary value")
                                ),
                            ),
                        ),
                    ),
                )
                inner.change_variable("Position", number(1))

            body.repeat(list_length("FF1", lists), apply_gelu)
            matrix_multiply(body, "FF1", "FF2", ff2, ff2b, dimensions, feedforward)
            residual(body, "Hidden2", "FF2", "Hidden")

        layer_norm(
            body,
            "Hidden",
            "Logits",
            "final_norm_weight",
            "final_norm_bias",
            last_only=True,
        )
        body.delete_all("Scores")
        body.set_variable("Best score", number(-1_000_000))
        body.set_variable("Best token", number(2))
        body.set_variable("Candidate", number(2))

        def score_token(inner: BlockBuilder) -> None:
            inner.set_variable("Accumulator", number(0))
            inner.set_variable("Dimension", number(1))

            def sum_logit(dim_body: BlockBuilder) -> None:
                embedding_index = make_index(
                    v("Candidate"), dimensions, v("Dimension")
                )
                dim_body.change_variable(
                    "Accumulator",
                    multiply(
                        item("Logits", v("Dimension")),
                        w("embedding", embedding_index),
                    ),
                )
                dim_body.change_variable("Dimension", number(1))

            inner.repeat(number(dimensions), sum_logit)

            def update_maximum(best: BlockBuilder) -> None:
                best.set_variable("Best score", v("Accumulator"))
                best.set_variable("Best token", v("Candidate"))

            inner.conditional(
                Expression(
                    "operator_gt",
                    inputs={
                        "OPERAND1": v("Accumulator"),
                        "OPERAND2": v("Best score"),
                    },
                ),
                update_maximum,
            )
            if temperature > 0:
                inner.add_to_list("Scores", v("Accumulator"))
            inner.change_variable("Candidate", number(1))

        body.repeat(number(len(words) - 1), score_token)
        if temperature == 0:
            body.set_variable("Next token", v("Best token"))
        else:
            body.set_variable("Total weight", number(0))
            body.set_variable("Position", number(1))

            def normalize_logit(inner: BlockBuilder) -> None:
                inner.set_variable(
                    "Temporary value",
                    mathop(
                        "e ^",
                        divide(
                            subtract(
                                item("Scores", v("Position")), v("Best score")
                            ),
                            number(temperature),
                        ),
                    ),
                )
                inner.replace_list_item(
                    "Scores", v("Position"), v("Temporary value")
                )
                inner.change_variable("Total weight", v("Temporary value"))
                inner.change_variable("Position", number(1))

            body.repeat(number(len(words) - 1), normalize_logit)
            body.set_variable(
                "Random threshold",
                Expression(
                    "operator_random",
                    inputs={"FROM": number(0), "TO": v("Total weight")},
                ),
            )
            body.set_variable("Cumulative weight", number(0))
            body.set_variable("Position", number(1))
            body.set_variable("Candidate", number(2))
            body.set_variable("Next token", number(0))

            def sample_token(inner: BlockBuilder) -> None:
                inner.change_variable(
                    "Cumulative weight", item("Scores", v("Position"))
                )

                def select_candidate(selected: BlockBuilder) -> None:
                    selected.set_variable("Next token", v("Candidate"))

                inner.conditional(
                    Expression(
                        "operator_and",
                        inputs={
                            "OPERAND1": Expression(
                                "operator_not",
                                inputs={
                                    "OPERAND": Expression(
                                        "operator_gt",
                                        inputs={
                                            "OPERAND1": v("Random threshold"),
                                            "OPERAND2": v("Cumulative weight"),
                                        },
                                    )
                                },
                            ),
                            "OPERAND2": Expression(
                                "operator_equals",
                                inputs={
                                    "OPERAND1": v("Next token"),
                                    "OPERAND2": number(0),
                                },
                            ),
                        },
                    ),
                    select_candidate,
                )
                inner.change_variable("Position", number(1))
                inner.change_variable("Candidate", number(1))

            body.repeat(number(len(words) - 1), sample_token)
            body.conditional(
                Expression(
                    "operator_lt",
                    inputs={
                        "OPERAND1": v("Next token"),
                        "OPERAND2": number(1),
                    },
                ),
                lambda fallback: fallback.set_variable(
                    "Next token", v("Best token")
                ),
            )
        def announce_first_token(inner: BlockBuilder) -> None:
            inner.broadcast("First Token", first_token_broadcast_id)
            inner.set_variable("Has Generated Token", number(1))

        body.conditional(
            Expression(
                "operator_equals",
                inputs={
                    "OPERAND1": v("Has Generated Token"),
                    "OPERAND2": number(0),
                },
            ),
            announce_first_token,
        )
        body.set_variable("Loader Active", number(0))
        body.add_to_list("History", v("Next token"))
        body.set_variable("Text Token Index", v("Next token"))
        body.broadcast_and_wait("Draw Word", draw_word_broadcast_id)
        body.set_variable(
            "Output",
            Expression(
                "operator_join",
                inputs={
                    "STRING1": v("Output"),
                    "STRING2": Expression(
                        "operator_join",
                        inputs={
                            "STRING1": text(" "),
                            "STRING2": item("Vocabulary", v("Next token")),
                        },
                    ),
                },
            ),
        )
        def trim_history(inner: BlockBuilder) -> None:
            inner.delete_list_item("History", number(1))

        body.conditional(
            Expression(
                "operator_gt",
                inputs={
                    "OPERAND1": list_length("History", lists),
                    "OPERAND2": number(context_length),
                },
            ),
            trim_history,
        )

    builder.repeat(number(generation_length), generate_token)
    builder.broadcast("Response", response_broadcast_id)

    reset = BlockBuilder(blocks, variables, lists)
    reset.add("event_whenflagclicked", top_level=True)
    reset.set_variable("Output", text(""))
    reset.set_variable("Text Token Index", number(0))
    reset.set_variable("Is Generating", number(0))
    reset.set_variable("Loader Active", number(0))
    reset.broadcast("Clear Text", clear_text_broadcast_id)
    reset.add("looks_setsizeto", inputs={"SIZE": number(92)})

    return {
        "isStage": False,
        "name": "Basalt 1 Story Model",
        "variables": scratch_variables,
        "lists": scratch_lists,
        "broadcasts": {},
        "blocks": blocks,
        "comments": {},
        "currentCostume": 0,
        "costumes": [
            {
                "name": "costume1",
                "bitmapResolution": 1,
                "dataFormat": "svg",
                "assetId": "8b55729b6b7832896b5c33251d3a1cc3",
                "md5ext": "8b55729b6b7832896b5c33251d3a1cc3.svg",
                "rotationCenterX": 96.65218478246558,
                "rotationCenterY": 90.09949428873907,
            }
        ],
        "sounds": [],
        "volume": 100,
        "layerOrder": 3,
        "visible": True,
        "x": -150,
        "y": 100,
        "size": 92,
        "direction": 90,
        "draggable": False,
        "rotationStyle": "all around",
    }


def load_ui_concept(path: Path) -> tuple[dict, dict[str, bytes]]:
    if not path.is_file():
        raise FileNotFoundError(f"Scratch UI concept not found: {path}")
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt UI concept archive member: {bad_member}")
        project = json.loads(archive.read("project.json"))
        assets = {
            name: archive.read(name)
            for name in archive.namelist()
            if name != "project.json"
        }
    if not isinstance(project, dict) or not isinstance(project.get("targets"), list):
        raise ValueError("UI concept must contain a Scratch 3 project.")
    stage = next(
        (target for target in project["targets"] if target.get("isStage")),
        None,
    )
    if stage:
        for costume in stage.get("costumes", []):
            if costume.get("dataFormat") != "svg":
                continue
            old_name = costume["md5ext"]
            svg = assets[old_name].replace(b"#262626", b"#242424")
            if svg == assets[old_name]:
                continue
            asset_id = hashlib.md5(svg).hexdigest()
            costume["assetId"] = asset_id
            costume["md5ext"] = f"{asset_id}.svg"
            del assets[old_name]
            assets[costume["md5ext"]] = svg
    return project, assets


def _add_broadcast_receiver(
    target: dict,
    name: str,
    broadcast_id: str,
    action: str,
) -> None:
    builder = BlockBuilder(target["blocks"], {}, {})
    builder.add(
        "event_whenbroadcastreceived",
        fields={"BROADCAST_OPTION": [name, broadcast_id]},
        top_level=True,
    )
    builder.add(action)


def _add_flag_receiver(target: dict, action: str) -> None:
    builder = BlockBuilder(target["blocks"], {}, {})
    builder.add("event_whenflagclicked", top_level=True)
    builder.add(action)


def _asset_costume(name: str, data: bytes, data_format: str, width: float, height: float) -> dict:
    asset_id = hashlib.md5(data).hexdigest()
    return {
        "name": name,
        "bitmapResolution": 1,
        "dataFormat": data_format,
        "assetId": asset_id,
        "md5ext": f"{asset_id}.{data_format}",
        "rotationCenterX": width / 2,
        "rotationCenterY": height / 2,
    }


def _svg_target(
    name: str,
    svg: bytes,
    width: float,
    height: float,
    x: float,
    y: float,
    layer: int,
    costume_name: str = "costume1",
) -> tuple[dict, dict[str, bytes]]:
    costume = _asset_costume(costume_name, svg, "svg", width, height)
    return (
        {
            "isStage": False,
            "name": name,
            "variables": {},
            "lists": {},
            "broadcasts": {},
            "blocks": {},
            "comments": {},
            "currentCostume": 0,
            "costumes": [costume],
            "sounds": [],
            "volume": 100,
            "layerOrder": layer,
            "visible": True,
            "x": x,
            "y": y,
            "size": 100,
            "direction": 90,
            "draggable": False,
            "rotationStyle": "all around",
        },
        {costume["md5ext"]: svg},
    )


def _build_composer(
    broadcast_ids: dict[str, str],
    input_variables: dict[str, str],
    input_lists: dict[str, str],
) -> tuple[dict, dict, dict, dict[str, bytes]]:
    composer_blocks: dict[str, dict] = {}
    composer: dict = {}
    variables = input_variables
    lists = input_lists

    def v(name: str) -> Expression:
        return variable(name, variables)

    def compare(opcode: str, left: object, right: object) -> Expression:
        return Expression(opcode, inputs={"OPERAND1": left, "OPERAND2": right})

    svg_assets: dict[str, bytes] = {}
    composer_costumes = []
    for line_count in range(1, 6):
        height = 48 + (line_count - 1) * 16
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="360" height="{height}" '
            f'viewBox="0 0 360 {height}">'
            f'<rect x="1" y="1" width="358" height="{height - 2}" rx="18" '
            'fill="#24262d" stroke="#414550" stroke-width="2"/>'
            f'<circle cx="330" cy="{height / 2}" r="14" fill="#00afff"/>'
            f'<path d="M324 {height / 2}h12m-5-5 5 5-5 5" fill="none" '
            'stroke="#ffffff" stroke-width="2" stroke-linecap="round" '
            'stroke-linejoin="round"/>'
            "</svg>"
        ).encode("utf-8")
        costume = _asset_costume(f"Input {line_count} line", svg, "svg", 360, height)
        composer_costumes.append(costume)
        svg_assets[costume["md5ext"]] = svg

    composer.update(
        {
            "isStage": False,
            "name": "Composer",
            "variables": {},
            "lists": {},
            "broadcasts": {},
            "blocks": composer_blocks,
            "comments": {},
            "currentCostume": 0,
            "costumes": composer_costumes,
            "sounds": [],
            "volume": 100,
            "layerOrder": 4,
            "visible": True,
            "x": 0,
            "y": -56,
            "size": 100,
            "direction": 90,
            "draggable": False,
            "rotationStyle": "all around",
        }
    )

    flag = BlockBuilder(composer_blocks, variables, lists)
    flag.add("event_whenflagclicked", top_level=True)
    for name, value in (
        ("Composer Text", text("")),
        ("Composer Input Active", number(0)),
        ("Composer Cursor X", number(-156)),
        ("Composer Cursor Y", number(-56)),
        ("Composer Base Y", number(-56)),
        ("Composer Line Count", number(1)),
        ("Composer Character", text("")),
        ("Composer Glyph Index", number(1)),
        ("Composer Scan Position", number(1)),
        ("Composer Rebuilt Text", text("")),
        ("Composer Move Delta", number(0)),
    ):
        flag.set_variable(name, value)
    flag.add("motion_gotoxy", inputs={"X": number(0), "Y": number(-56)})
    flag.add(
        "looks_switchcostumeto", inputs={"COSTUME": text("Input 1 line")}
    )
    flag.add("looks_show")

    click = BlockBuilder(composer_blocks, variables, lists)
    click.add("event_whenthisspriteclicked", top_level=True)

    def click_to_submit(body: BlockBuilder) -> None:
        def submit_if_nonempty(inner: BlockBuilder) -> None:
            def submit(submit_body: BlockBuilder) -> None:
                submit_body.set_variable("Composer Input Active", number(0))
                submit_body.broadcast(
                    "Submit Prompt", broadcast_ids["Submit Prompt"]
                )

            inner.conditional(
                Expression(
                    "operator_not",
                    inputs={
                        "OPERAND": Expression(
                            "operator_equals",
                            inputs={
                                "OPERAND1": v("Composer Text"),
                                "OPERAND2": text(""),
                            },
                        )
                    },
                ),
                submit,
            )

        body.conditional(
            compare(
                "operator_equals",
                v("Composer Input Active"),
                number(1),
            ),
            submit_if_nonempty,
            else_body=lambda idle: idle.broadcast(
                "Focus Composer", broadcast_ids["Focus Composer"]
            ),
        )

    click_to_submit(click)

    focus = BlockBuilder(composer_blocks, variables, lists)
    focus.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "Focus Composer",
                broadcast_ids["Focus Composer"],
            ]
        },
        top_level=True,
    )

    def focus_if_idle(body: BlockBuilder) -> None:
        def begin_focus(inner: BlockBuilder) -> None:
            inner.set_variable("Composer Input Active", number(1))
            inner.set_variable("Composer Text", text(""))
            inner.set_variable("Composer Line Count", number(1))
            inner.set_variable("Composer Cursor X", number(-156))
            inner.set_variable("Composer Cursor Y", v("Composer Base Y"))
            inner.add(
                "looks_switchcostumeto",
                inputs={"COSTUME": text("Input 1 line")},
            )
            inner.broadcast_and_wait(
                "Clear Composer Text", broadcast_ids["Clear Composer Text"]
            )
            inner.broadcast(
                "Move Composer Cursor", broadcast_ids["Move Composer Cursor"]
            )

        body.conditional(
            compare(
                "operator_equals",
                v("Composer Input Active"),
                number(0),
            ),
            begin_focus,
        )

    focus.conditional(
        compare("operator_equals", v("Is Generating"), number(0)),
        focus_if_idle,
    )

    def add_key_handler(key_name: str, character: str) -> None:
        handler = BlockBuilder(composer_blocks, variables, lists)
        block_id = handler.add(
            "event_whenkeypressed",
            fields={"KEY_OPTION": [key_name, None]},
            top_level=True,
        )
        composer_blocks[block_id]["y"] = 100 + len(composer_blocks) * 8

        def append_character(body: BlockBuilder) -> None:
            def append_if_room(inner: BlockBuilder) -> None:
                inner.set_variable("Composer Character", text(character))
                inner.set_variable(
                    "Composer Glyph Index",
                    Expression(
                        "data_itemnumoflist",
                        inputs={"ITEM": v("Composer Character")},
                        fields={
                            "LIST": ["Composer Glyphs", lists["Composer Glyphs"]]
                        },
                    ),
                )
                inner.set_variable(
                    "Composer Text",
                    Expression(
                        "operator_join",
                        inputs={
                            "STRING1": v("Composer Text"),
                            "STRING2": v("Composer Character"),
                        },
                    ),
                )
                inner.broadcast_and_wait(
                    "Append Composer Glyph",
                    broadcast_ids["Append Composer Glyph"],
                )

            body.conditional(
                compare(
                    "operator_lt",
                    Expression(
                        "operator_length",
                        inputs={"STRING": v("Composer Text")},
                    ),
                    number(160),
                ),
                append_if_room,
            )

        handler.conditional(
            compare("operator_equals", v("Composer Input Active"), number(1)),
            append_character,
        )

    for letter in "abcdefghijklmnopqrstuvwxyz":
        add_key_handler(letter, letter)
    for digit in "0123456789":
        add_key_handler(digit, digit)
    add_key_handler("space", " ")
    for punctuation in (".", ",", "?", "!", "'", "-", ":", ";"):
        add_key_handler(punctuation, punctuation)

    def remove_character(body: BlockBuilder) -> None:
        def rebuild_if_nonempty(inner: BlockBuilder) -> None:
            inner.set_variable("Composer Rebuilt Text", text(""))
            inner.set_variable("Composer Scan Position", number(1))

            def copy_all_but_last(copy_body: BlockBuilder) -> None:
                copy_body.set_variable(
                    "Composer Character",
                    Expression(
                        "operator_letter_of",
                        inputs={
                            "LETTER": v("Composer Scan Position"),
                            "STRING": v("Composer Text"),
                        },
                    ),
                )
                copy_body.set_variable(
                    "Composer Rebuilt Text",
                    Expression(
                        "operator_join",
                        inputs={
                            "STRING1": v("Composer Rebuilt Text"),
                            "STRING2": v("Composer Character"),
                        },
                    ),
                )
                copy_body.change_variable("Composer Scan Position", number(1))

            inner.repeat(
                Expression(
                    "operator_subtract",
                    inputs={
                        "NUM1": Expression(
                            "operator_length",
                            inputs={"STRING": v("Composer Text")},
                        ),
                        "NUM2": number(1),
                    },
                ),
                copy_all_but_last,
            )
            inner.set_variable("Composer Text", v("Composer Rebuilt Text"))
            inner.broadcast_and_wait(
                "Clear Composer Text", broadcast_ids["Clear Composer Text"]
            )
            inner.set_variable("Composer Scan Position", number(1))

            def redraw_character(redraw: BlockBuilder) -> None:
                redraw.set_variable(
                    "Composer Character",
                    Expression(
                        "operator_letter_of",
                        inputs={
                            "LETTER": v("Composer Scan Position"),
                            "STRING": v("Composer Text"),
                        },
                    ),
                )
                redraw.set_variable(
                    "Composer Glyph Index",
                    Expression(
                        "data_itemnumoflist",
                        inputs={"ITEM": v("Composer Character")},
                        fields={
                            "LIST": ["Composer Glyphs", lists["Composer Glyphs"]]
                        },
                    ),
                )
                redraw.broadcast_and_wait(
                    "Append Composer Glyph",
                    broadcast_ids["Append Composer Glyph"],
                )
                redraw.change_variable("Composer Scan Position", number(1))

            inner.repeat(
                Expression(
                    "operator_length",
                    inputs={"STRING": v("Composer Text")},
                ),
                redraw_character,
            )

        body.conditional(
            compare(
                "operator_gt",
                Expression(
                    "operator_length",
                    inputs={"STRING": v("Composer Text")},
                ),
                number(0),
            ),
            rebuild_if_nonempty,
        )

    for key_name in ("backspace", "left arrow"):
        delete_handler = BlockBuilder(composer_blocks, variables, lists)
        delete_handler.add(
            "event_whenkeypressed",
            fields={"KEY_OPTION": [key_name, None]},
            top_level=True,
        )
        delete_handler.conditional(
            compare("operator_equals", v("Composer Input Active"), number(1)),
            remove_character,
        )

    enter = BlockBuilder(composer_blocks, variables, lists)
    enter.add(
        "event_whenkeypressed",
        fields={"KEY_OPTION": ["enter", None]},
        top_level=True,
    )

    def submit_if_nonempty(body: BlockBuilder) -> None:
        def submit(inner: BlockBuilder) -> None:
            inner.set_variable("Composer Input Active", number(0))
            inner.broadcast("Submit Prompt", broadcast_ids["Submit Prompt"])

        body.conditional(
            Expression(
                "operator_not",
                inputs={
                    "OPERAND": Expression(
                        "operator_equals",
                        inputs={
                            "OPERAND1": v("Composer Text"),
                            "OPERAND2": text(""),
                        },
                    )
                },
            ),
            submit,
        )

    enter.conditional(
        compare("operator_equals", v("Composer Input Active"), number(1)),
        submit_if_nonempty,
    )

    layout = BlockBuilder(composer_blocks, variables, lists)
    layout.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "Composer Layout Changed",
                broadcast_ids["Composer Layout Changed"],
            ]
        },
        top_level=True,
    )
    for line_count in range(1, 6):
        layout.conditional(
            compare(
                "operator_equals",
                v("Composer Line Count"),
                number(line_count),
            ),
            lambda body, n=line_count: body.add(
                "looks_switchcostumeto",
                inputs={"COSTUME": text(f"Input {n} line")},
            ),
        )

    animate = BlockBuilder(composer_blocks, variables, lists)
    animate.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "Submit Prompt",
                broadcast_ids["Submit Prompt"],
            ]
        },
        top_level=True,
    )

    def descend(body: BlockBuilder) -> None:
        body.change_variable("Composer Base Y", number(-8))
        body.change_variable("Composer Cursor Y", number(-8))
        body.change_variable("Composer Move Delta", number(-8))
        body.add("motion_changeyby", inputs={"DY": number(-8)})
        body.broadcast("Move Composer Glyphs", broadcast_ids["Move Composer Glyphs"])
        body.broadcast("Move Composer Cursor", broadcast_ids["Move Composer Cursor"])
        body.add("control_wait", inputs={"DURATION": number(0.03)})

    animate.repeat(
        number(8),
        lambda body: body.conditional(
            compare(
                "operator_gt",
                v("Composer Base Y"),
                number(-120),
            ),
            descend,
        ),
    )

    target = {
        **composer,
        "blocks": composer_blocks,
    }
    engine = _build_composer_text_engine(
        broadcast_ids, input_variables, input_lists
    )
    cursor = _build_composer_cursor(broadcast_ids, input_variables)
    svg_assets.update(engine[1])
    svg_assets.update(cursor[1])
    return target, engine[0], cursor[0], svg_assets


def _build_composer_text_engine(
    broadcast_ids: dict[str, str],
    variables: dict[str, str],
    lists: dict[str, str],
) -> tuple[dict, dict[str, bytes]]:
    local_names = ["Glyph Index", "Glyph X", "Glyph Y", "Is Clone"]
    local_variables = {name: uuid.uuid4().hex for name in local_names}
    block_variables = {**variables, **local_variables}
    blocks: dict[str, dict] = {}

    def v(name: str) -> Expression:
        return variable(name, block_variables)

    def compare(opcode: str, left: object, right: object) -> Expression:
        return Expression(opcode, inputs={"OPERAND1": left, "OPERAND2": right})

    glyphs = [chr(code) for code in range(32, 127)]
    assets: dict[str, bytes] = {}
    costumes = []
    for code, character in enumerate(glyphs, start=1):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="8" height="16" '
            'viewBox="0 0 8 16">'
            f'<text x="0" y="13" fill="#f4f6fa" font-family="monospace" '
            f'font-size="13">{html.escape(character)}</text></svg>'
        ).encode("utf-8")
        costume = _asset_costume(f"glyph {code}", svg, "svg", 8, 16)
        costumes.append(costume)
        assets[costume["md5ext"]] = svg

    flag = BlockBuilder(blocks, block_variables, lists)
    flag.add("event_whenflagclicked", top_level=True)
    flag.set_variable("Is Clone", number(0))
    flag.add("looks_hide")

    clone = BlockBuilder(blocks, block_variables, lists)
    clone.add("control_start_as_clone", top_level=True)
    clone.set_variable("Is Clone", number(1))
    clone.add("looks_switchcostumeto", inputs={"COSTUME": v("Glyph Index")})
    clone.add(
        "motion_gotoxy", inputs={"X": v("Glyph X"), "Y": v("Glyph Y")}
    )
    clone.add("looks_show")

    append = BlockBuilder(blocks, block_variables, lists)
    append.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "Append Composer Glyph",
                broadcast_ids["Append Composer Glyph"],
            ]
        },
        top_level=True,
    )

    def append_one(body: BlockBuilder) -> None:
        def wrap_line(wrap: BlockBuilder) -> None:
            wrap.set_variable("Composer Move Delta", number(8))
            wrap.broadcast_and_wait(
                "Shift Composer Glyphs",
                broadcast_ids["Shift Composer Glyphs"],
            )
            wrap.set_variable("Composer Cursor X", number(-156))
            wrap.change_variable("Composer Cursor Y", number(-8))
            wrap.change_variable("Composer Line Count", number(1))
            wrap.broadcast_and_wait(
                "Composer Layout Changed",
                broadcast_ids["Composer Layout Changed"],
            )

        body.conditional(
            compare(
                "operator_gt",
                Expression(
                    "operator_add",
                    inputs={
                        "NUM1": v("Composer Cursor X"),
                        "NUM2": number(8),
                    },
                ),
                number(152),
            ),
            wrap_line,
        )
        body.set_variable("Glyph Index", v("Composer Glyph Index"))
        body.set_variable("Glyph X", v("Composer Cursor X"))
        body.set_variable("Glyph Y", v("Composer Cursor Y"))
        body.add(
            "control_create_clone_of",
            inputs={
                "CLONE_OPTION": Expression(
                    "control_create_clone_of_menu",
                    fields={"CLONE_OPTION": ["_myself_", None]},
                    shadow=True,
                )
            },
        )
        body.change_variable("Composer Cursor X", number(8))
        body.broadcast_and_wait(
            "Move Composer Cursor", broadcast_ids["Move Composer Cursor"]
        )

    append.conditional(
        compare("operator_equals", v("Is Clone"), number(0)),
        append_one,
    )

    clear = BlockBuilder(blocks, block_variables, lists)
    clear.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "Clear Composer Text",
                broadcast_ids["Clear Composer Text"],
            ]
        },
        top_level=True,
    )

    def clear_target(body: BlockBuilder) -> None:
        def remove(clone_body: BlockBuilder) -> None:
            clone_body.add("control_delete_this_clone")

        def reset(original: BlockBuilder) -> None:
            original.set_variable("Composer Cursor X", number(-156))
            original.set_variable("Composer Cursor Y", v("Composer Base Y"))
            original.set_variable("Composer Line Count", number(1))
            original.add("looks_hide")
            original.broadcast_and_wait(
                "Composer Layout Changed",
                broadcast_ids["Composer Layout Changed"],
            )

        body.conditional(
            compare("operator_gt", v("Is Clone"), number(0)), remove
        )
        body.conditional(
            compare("operator_equals", v("Is Clone"), number(0)), reset
        )

    clear_target(clear)

    def receiver(broadcast_name: str) -> BlockBuilder:
        builder = BlockBuilder(blocks, block_variables, lists)
        builder.add(
            "event_whenbroadcastreceived",
            fields={
                "BROADCAST_OPTION": [broadcast_name, broadcast_ids[broadcast_name]]
            },
            top_level=True,
        )
        return builder

    shift = receiver("Shift Composer Glyphs")
    shift.conditional(
        compare("operator_gt", v("Is Clone"), number(0)),
        lambda body: (
            body.change_variable("Glyph Y", v("Composer Move Delta")),
            body.add(
                "motion_gotoxy",
                inputs={"X": v("Glyph X"), "Y": v("Glyph Y")},
            ),
        ),
    )

    move = receiver("Move Composer Glyphs")
    move.conditional(
        compare("operator_gt", v("Is Clone"), number(0)),
        lambda body: (
            body.change_variable("Glyph Y", v("Composer Move Delta")),
            body.add(
                "motion_gotoxy",
                inputs={"X": v("Glyph X"), "Y": v("Glyph Y")},
            ),
        ),
    )

    return (
        {
            "isStage": False,
            "name": "Composer Text Engine",
            "variables": {
                local_variables[name]: [name, 0] for name in local_names
            },
            "lists": {},
            "broadcasts": {},
            "blocks": blocks,
            "comments": {},
            "currentCostume": 0,
            "costumes": costumes,
            "sounds": [],
            "volume": 100,
            "layerOrder": 5,
            "visible": False,
            "x": -156,
            "y": 0,
            "size": 100,
            "direction": 90,
            "draggable": False,
            "rotationStyle": "all around",
        },
        assets,
    )


def _build_composer_cursor(
    broadcast_ids: dict[str, str],
    variables: dict[str, str],
) -> tuple[dict, dict[str, bytes]]:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="2" height="16" '
        'viewBox="0 0 2 16"><rect width="2" height="16" '
        'fill="#f4f6fa"/></svg>'
    ).encode("utf-8")
    target, assets = _svg_target(
        "Composer Cursor", svg, 2, 16, -156, 0, 6, "cursor"
    )
    blocks: dict[str, dict] = {}

    blink = BlockBuilder(blocks, variables, {})
    blink.add("event_whenflagclicked", top_level=True)
    blink.add("looks_hide")

    def blink_once(body: BlockBuilder) -> None:
        def active(active_body: BlockBuilder) -> None:
            active_body.add("looks_show")
            active_body.add("control_wait", inputs={"DURATION": number(0.35)})
            active_body.add("looks_hide")
            active_body.add("control_wait", inputs={"DURATION": number(0.35)})

        def idle(idle_body: BlockBuilder) -> None:
            idle_body.add("looks_hide")
            idle_body.add("control_wait", inputs={"DURATION": number(0.1)})

        body.conditional(
            Expression(
                "operator_equals",
                inputs={
                    "OPERAND1": variable("Composer Input Active", variables),
                    "OPERAND2": number(1),
                },
            ),
            active,
            else_body=idle,
        )

    blink.forever(blink_once)
    for name in ("Move Composer Cursor",):
        move = BlockBuilder(blocks, variables, {})
        move.add(
            "event_whenbroadcastreceived",
            fields={
                "BROADCAST_OPTION": [name, broadcast_ids[name]]
            },
            top_level=True,
        )
        move.add(
            "motion_gotoxy",
            inputs={
                "X": variable("Composer Cursor X", variables),
                "Y": variable("Composer Cursor Y", variables),
            },
        )
        move.add("looks_show")
    hide = BlockBuilder(blocks, variables, {})
    hide.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "Submit Prompt",
                broadcast_ids["Submit Prompt"],
            ]
        },
        top_level=True,
    )
    hide.add("looks_hide")
    target["blocks"] = blocks
    target["visible"] = False
    return target, assets


def _build_prompt_hint(
    broadcast_ids: dict[str, str],
) -> tuple[dict, dict[str, bytes]]:
    hint_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="360" height="30" '
        'viewBox="0 0 360 30">'
        '<text x="180" y="22" text-anchor="middle" fill="#f4f6fa" '
        'font-family="Arial,sans-serif" font-size="18" font-weight="600">'
        'What story should we make?</text></svg>'
    ).encode("utf-8")
    hint, hint_assets = _svg_target(
        "Prompt Hint", hint_svg, 360, 30, 0, 50, 12
    )
    hint_flag = BlockBuilder(hint["blocks"], {}, {})
    hint_flag.add("event_whenflagclicked", top_level=True)
    hint_flag.add("looks_show")
    _add_broadcast_receiver(
        hint, "Submit Prompt", broadcast_ids["Submit Prompt"], "looks_hide"
    )
    return hint, hint_assets


def _build_ai_cursor(
    broadcast_ids: dict[str, str],
    variables: dict[str, str],
) -> tuple[dict, dict[str, bytes]]:
    cursor_svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
        'viewBox="0 0 24 24"><circle cx="12" cy="12" r="11" '
        'fill="#00afff" opacity="0.18"/>'
    ]
    cursor_costumes = []
    cursor_assets: dict[str, bytes] = {}
    for frame in range(13):
        if frame == 0:
            wedge = ""
        elif frame == 12:
            wedge = '<circle cx="12" cy="12" r="11" fill="#00afff"/>'
        else:
            fraction = frame / 12
            angle = -math.pi / 2 + fraction * math.tau
            end_x = 12 + 11 * math.cos(angle)
            end_y = 12 + 11 * math.sin(angle)
            large_arc = 1 if fraction > 0.5 else 0
            wedge = (
                '<path d="M12 12 L12 1 A11 11 0 '
                f'{large_arc} 1 {end_x:.4f} {end_y:.4f} Z" '
                'fill="#00afff"/>'
            )
        svg = (cursor_svg[0] + wedge + "</svg>").encode("utf-8")
        costume = _asset_costume(f"{frame * 100 // 12}%", svg, "svg", 24, 24)
        cursor_costumes.append(costume)
        cursor_assets[costume["md5ext"]] = svg

    target, _ = _svg_target(
        "AI Output Cursor", cursor_assets[cursor_costumes[0]["md5ext"]],
        24, 24, -300, -200, 7,
    )
    target["costumes"] = cursor_costumes
    target["variables"] = {"loader-frame": ["Loader Frame", 0]}
    blocks = target["blocks"]
    local_variables = {**variables, "Loader Frame": "loader-frame"}

    def v(name: str) -> Expression:
        return variable(name, local_variables)

    def compare(opcode: str, left: object, right: object) -> Expression:
        return Expression(opcode, inputs={"OPERAND1": left, "OPERAND2": right})

    flag = BlockBuilder(blocks, local_variables, {})
    flag.add("event_whenflagclicked", top_level=True)
    flag.add("looks_hide")
    flag.add(
        "motion_gotoxy",
        inputs={"X": number(-300), "Y": number(-200)},
    )
    flag.add("looks_switchcostumeto", inputs={"COSTUME": text("0%")})

    move = BlockBuilder(blocks, local_variables, {})
    move.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "Move Text Cursor",
                broadcast_ids["Move Text Cursor"],
            ]
        },
        top_level=True,
    )
    move.add(
        "motion_gotoxy",
        inputs={
            "X": v("Text Cursor X"),
            "Y": v("Text Cursor Y"),
        },
    )

    first = BlockBuilder(blocks, local_variables, {})
    first.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "First Token",
                broadcast_ids["First Token"],
            ]
        },
        top_level=True,
    )
    first.add(
        "looks_switchcostumeto",
        inputs={"COSTUME": text("100%")},
    )
    first.add("looks_show")

    clear = BlockBuilder(blocks, local_variables, {})
    clear.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "Clear Text",
                broadcast_ids["Clear Text"],
            ]
        },
        top_level=True,
    )
    clear.set_variable("Loader Active", number(0))
    clear.add("looks_hide")
    clear.add("looks_switchcostumeto", inputs={"COSTUME": text("0%")})

    response = BlockBuilder(blocks, local_variables, {})
    response.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "Response",
                broadcast_ids["Response"],
            ]
        },
        top_level=True,
    )
    response.set_variable("Is Generating", number(0))
    response.set_variable("Loader Active", number(0))
    response.add("looks_switchcostumeto", inputs={"COSTUME": text("100%")})
    response.add("looks_show")

    focus = BlockBuilder(blocks, local_variables, {})
    focus.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "Focus Composer",
                broadcast_ids["Focus Composer"],
            ]
        },
        top_level=True,
    )
    focus.add("looks_hide")

    token_started = BlockBuilder(blocks, local_variables, {})
    token_started.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "Token Started",
                broadcast_ids["Token Started"],
            ]
        },
        top_level=True,
    )
    token_started.set_variable("Loader Frame", number(0))
    token_started.add("looks_switchcostumeto", inputs={"COSTUME": text("0%")})
    token_started.add("looks_show")

    loop = BlockBuilder(blocks, local_variables, {})
    loop.add("event_whenflagclicked", top_level=True)

    def advance_loader(body: BlockBuilder) -> None:
        def while_loading(inner: BlockBuilder) -> None:
            def advance_if_incomplete(frame: BlockBuilder) -> None:
                frame.add("looks_nextcostume")
                frame.change_variable("Loader Frame", number(1))
                frame.add("control_wait", inputs={"DURATION": number(0.75)})

            inner.conditional(
                compare("operator_lt", v("Loader Frame"), number(12)),
                advance_if_incomplete,
                else_body=lambda complete: complete.add(
                    "control_wait", inputs={"DURATION": number(0.1)}
                ),
            )

        body.conditional(
            compare("operator_equals", v("Loader Active"), number(1)),
            while_loading,
            else_body=lambda idle: idle.add(
                "control_wait", inputs={"DURATION": number(0.1)}
            ),
        )

    loop.forever(advance_loader)
    target["blocks"] = blocks
    target["visible"] = False
    return target, cursor_assets


def _build_text_engine(
    words: list[str],
    broadcast_ids: dict[str, str],
    shared_variables: dict[str, str],
    shared_lists: dict[str, str],
) -> tuple[dict, dict[str, bytes]]:
    local_names = ["Glyph index", "Glyph X", "Glyph Y", "Word width", "Is clone"]
    local_variables = {name: uuid.uuid4().hex for name in local_names}
    variables = {**shared_variables, **local_variables}
    blocks: dict[str, dict] = {}

    def v(name: str) -> Expression:
        return variable(name, variables)

    def comparison(opcode: str, left: object, right: object) -> Expression:
        return Expression(opcode, inputs={"OPERAND1": left, "OPERAND2": right})

    def not_a_clone(body: BlockBuilder, action: Callable[[BlockBuilder], None]) -> None:
        body.conditional(
            comparison("operator_equals", v("Is clone"), number(0)),
            action,
        )

    def draw_word(body: BlockBuilder) -> None:
        body.set_variable("Glyph index", v("Text Token Index"))
        body.set_variable(
            "Word width",
            operator(
                "operator_add",
                operator(
                    "operator_multiply",
                    Expression(
                        "operator_length",
                        inputs={
                            "STRING": list_item(
                                "Text Vocabulary", v("Glyph index"), shared_lists
                            )
                        },
                    ),
                    number(8),
                ),
                number(4),
            ),
        )

        def wrap_line(wrap: BlockBuilder) -> None:
            wrap.set_variable("Text Cursor X", number(-156))
            wrap.change_variable("Text Cursor Y", number(-24))

        body.conditional(
            comparison(
                "operator_gt",
                operator("operator_add", v("Text Cursor X"), v("Word width")),
                number(156),
            ),
            wrap_line,
        )

        def scroll_output(scroll: BlockBuilder) -> None:
            scroll.broadcast("Scroll Text", broadcast_ids["Scroll Text"])
            scroll.add("control_wait", inputs={"DURATION": number(0.02)})
            scroll.change_variable("Text Cursor Y", number(24))

        body.conditional(
            comparison("operator_lt", v("Text Cursor Y"), number(-150)),
            scroll_output,
        )
        body.set_variable(
            "Glyph X",
            operator(
                "operator_add",
                v("Text Cursor X"),
                operator("operator_divide", v("Word width"), number(2)),
            ),
        )
        body.set_variable("Glyph Y", v("Text Cursor Y"))
        body.add(
            "control_create_clone_of",
            inputs={
                "CLONE_OPTION": Expression(
                    "control_create_clone_of_menu",
                    fields={"CLONE_OPTION": ["_myself_", None]},
                    shadow=True,
                )
            },
        )
        body.change_variable(
            "Text Cursor X",
            operator("operator_add", v("Word width"), number(8)),
        )
        body.broadcast("Move Text Cursor", broadcast_ids["Move Text Cursor"])

    flag = BlockBuilder(blocks, variables, shared_lists)
    flag.add("event_whenflagclicked", top_level=True)
    flag.set_variable("Is clone", number(0))
    flag.set_variable("Text Cursor X", number(-156))
    flag.set_variable("Text Cursor Y", number(100))
    flag.add("looks_hide")

    clone = BlockBuilder(blocks, variables, shared_lists)
    clone.add("control_start_as_clone", top_level=True)
    clone.set_variable("Is clone", number(1))
    clone.add(
        "looks_switchcostumeto", inputs={"COSTUME": v("Glyph index")}
    )
    clone.add(
        "motion_gotoxy", inputs={"X": v("Glyph X"), "Y": v("Glyph Y")}
    )
    clone.add("looks_show")

    draw = BlockBuilder(blocks, variables, shared_lists)
    draw.add(
        "event_whenbroadcastreceived",
        fields={"BROADCAST_OPTION": ["Draw Word", broadcast_ids["Draw Word"]]},
        top_level=True,
    )
    not_a_clone(draw, draw_word)

    clear = BlockBuilder(blocks, variables, shared_lists)
    clear.add(
        "event_whenbroadcastreceived",
        fields={"BROADCAST_OPTION": ["Clear Text", broadcast_ids["Clear Text"]]},
        top_level=True,
    )

    def clear_target(body: BlockBuilder) -> None:
        def remove_clone(clone: BlockBuilder) -> None:
            clone.add("control_delete_this_clone")

        def reset_original(original: BlockBuilder) -> None:
            original.set_variable("Text Cursor X", number(-156))
            original.set_variable("Text Cursor Y", number(100))
            original.add("looks_hide")

        body.conditional(
            comparison("operator_gt", v("Is clone"), number(0)), remove_clone
        )
        body.conditional(
            comparison("operator_equals", v("Is clone"), number(0)),
            reset_original,
        )

    clear_target(clear)

    scroll = BlockBuilder(blocks, variables, shared_lists)
    scroll.add(
        "event_whenbroadcastreceived",
        fields={"BROADCAST_OPTION": ["Scroll Text", broadcast_ids["Scroll Text"]]},
        top_level=True,
    )

    def scroll_clone(body: BlockBuilder) -> None:
        def move_clone(clone: BlockBuilder) -> None:
            clone.change_variable("Glyph Y", number(24))
            clone.add(
                "motion_gotoxy", inputs={"X": v("Glyph X"), "Y": v("Glyph Y")}
            )

        body.conditional(
            comparison("operator_gt", v("Is clone"), number(0)), move_clone
        )

    scroll_clone(scroll)

    costume_assets: dict[str, bytes] = {}
    costumes = []
    for index, word in enumerate(words, start=1):
        width = max(8, len(word) * 8 + 4)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="18" '
            f'viewBox="0 0 {width} 18">'
            f'<text x="2" y="14" fill="#ececf1" font-family="monospace" '
            f'font-size="12">{html.escape(word)}</text></svg>'
        ).encode("utf-8")
        asset_id = hashlib.md5(svg).hexdigest()
        costumes.append(
            {
                "name": word[:32] or f"token {index}",
                "bitmapResolution": 1,
                "dataFormat": "svg",
                "assetId": asset_id,
                "md5ext": f"{asset_id}.svg",
                "rotationCenterX": width / 2,
                "rotationCenterY": 9,
            }
        )
        costume_assets[f"{asset_id}.svg"] = svg
    target = {
        "isStage": False,
        "name": "Text Engine",
        "variables": {
            local_variables[name]: [name, 0] for name in local_names
        },
        "lists": {},
        "broadcasts": {},
        "blocks": blocks,
        "comments": {},
        "currentCostume": 0,
        "costumes": costumes,
        "sounds": [],
        "volume": 100,
        "layerOrder": 5,
        "visible": False,
        "x": -156,
        "y": 150,
        "size": 100,
        "direction": 90,
        "draggable": False,
        "rotationStyle": "all around",
    }
    return target, costume_assets


def build_project(
    words: list[str], vectors: list[list[float]], generation_length: int
) -> dict:
    if not words or len(words) != len(vectors):
        raise ValueError("Words and embedding vectors must have equal non-zero size.")
    dimensions = len(vectors[0])
    if dimensions < 1 or any(len(vector) != dimensions for vector in vectors):
        raise ValueError("All embedding vectors must have the same non-zero size.")
    sprite = build_sprite(words, vectors, generation_length)
    backdrop = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360">'
        '<rect width="480" height="360" fill="#ffffff"/></svg>'
    )
    backdrop_id = hashlib.md5(backdrop.encode("utf-8")).hexdigest()
    stage = {
        "isStage": True,
        "name": "Stage",
        "variables": {},
        "lists": {},
        "broadcasts": {},
        "blocks": {},
        "comments": {},
        "currentCostume": 0,
        "costumes": [
            {
                "name": "backdrop1",
                "bitmapResolution": 1,
                "dataFormat": "svg",
                "assetId": backdrop_id,
                "md5ext": f"{backdrop_id}.svg",
                "rotationCenterX": 240,
                "rotationCenterY": 180,
            }
        ],
        "sounds": [],
        "volume": 100,
        "layerOrder": 0,
        "tempo": 60,
        "videoTransparency": 50,
        "videoState": "on",
        "textToSpeechLanguage": None,
    }
    return {
        "targets": [stage, sprite],
        "monitors": [],
        "extensions": [],
        "meta": {"semver": "3.0.0", "vm": "0.2.0", "agent": "Scratch"},
    }


def build_full_project(
    words: list[str],
    weights: dict[str, list[float]],
    generation_length: int,
    temperature: float,
    dimensions: int,
    feedforward: int,
    context_length: int,
    heads: int,
    layer_count: int,
    ui_concept: dict,
) -> tuple[dict, dict[str, bytes]]:
    if generation_length < 1:
        raise ValueError("Generation length must be positive.")
    if len(words) < 3 or words[:2] != ["<PAD>", "<UNK>"]:
        raise ValueError("A Scratch model needs <PAD>, <UNK>, and a word.")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Generation temperature must be finite and non-negative.")
    ui_targets = {target["name"]: target for target in ui_concept["targets"]}
    BlockBuilder._used_ids.update(
        block_id
        for target in ui_concept["targets"]
        for block_id in target.get("blocks", {})
    )
    required_targets = {
        "Stage",
        "Composer",
        "Composer Cursor",
        "AI Output Cursor",
        "Thinking animation",
    }
    missing_targets = required_targets - ui_targets.keys()
    if missing_targets:
        raise ValueError(
            "UI concept is missing required targets: "
            + ", ".join(sorted(missing_targets))
        )
    stage = copy.deepcopy(ui_targets["Stage"])
    response_id = next(
        (
            message_id
            for message_id, message in stage.get("broadcasts", {}).items()
            if message == "Response"
        ),
        None,
    )
    if response_id is None:
        raise ValueError("UI concept must define a Response broadcast.")
    broadcast_ids = {
        "Thinking": uuid.uuid4().hex,
        "Clear Text": uuid.uuid4().hex,
        "Draw Word": uuid.uuid4().hex,
        "Scroll Text": uuid.uuid4().hex,
        "Move Text Cursor": uuid.uuid4().hex,
        "Submit Prompt": uuid.uuid4().hex,
        "Focus Composer": uuid.uuid4().hex,
        "First Token": uuid.uuid4().hex,
        "Clear Composer Text": uuid.uuid4().hex,
        "Append Composer Glyph": uuid.uuid4().hex,
        "Move Composer Cursor": uuid.uuid4().hex,
        "Shift Composer Glyphs": uuid.uuid4().hex,
        "Move Composer Glyphs": uuid.uuid4().hex,
        "Composer Layout Changed": uuid.uuid4().hex,
        "Token Started": uuid.uuid4().hex,
    }
    broadcast_ids["Response"] = response_id
    stage.setdefault("broadcasts", {}).update(
        {broadcast_id: name for name, broadcast_id in broadcast_ids.items()}
    )
    shared_variables = {
        name: uuid.uuid4().hex
        for name in (
            "Text Token Index",
            "Text Cursor X",
            "Text Cursor Y",
            "Is Generating",
            "Loader Active",
        )
    }
    input_variables = {
        name: uuid.uuid4().hex
        for name in (
            "Composer Text",
            "Composer Input Active",
            "Composer Cursor X",
            "Composer Cursor Y",
            "Composer Base Y",
            "Composer Line Count",
            "Composer Character",
            "Composer Glyph Index",
            "Composer Scan Position",
            "Composer Rebuilt Text",
            "Composer Move Delta",
        )
    }
    stage.setdefault("variables", {}).update(
        {
            shared_variables["Text Token Index"]: ["Text Token Index", 0],
            shared_variables["Text Cursor X"]: ["Text Cursor X", -156],
            shared_variables["Text Cursor Y"]: ["Text Cursor Y", 100],
            shared_variables["Is Generating"]: ["Is Generating", 0],
            shared_variables["Loader Active"]: ["Loader Active", 0],
            input_variables["Composer Text"]: ["Composer Text", ""],
            input_variables["Composer Input Active"]: ["Composer Input Active", 0],
            input_variables["Composer Cursor X"]: ["Composer Cursor X", -156],
            input_variables["Composer Cursor Y"]: ["Composer Cursor Y", -56],
            input_variables["Composer Base Y"]: ["Composer Base Y", -56],
            input_variables["Composer Line Count"]: ["Composer Line Count", 1],
            input_variables["Composer Character"]: ["Composer Character", ""],
            input_variables["Composer Glyph Index"]: ["Composer Glyph Index", 1],
            input_variables["Composer Scan Position"]: ["Composer Scan Position", 1],
            input_variables["Composer Rebuilt Text"]: ["Composer Rebuilt Text", ""],
            input_variables["Composer Move Delta"]: ["Composer Move Delta", 0],
        }
    )
    shared_lists = {"Text Vocabulary": uuid.uuid4().hex}
    stage.setdefault("lists", {})[shared_lists["Text Vocabulary"]] = [
        "Text Vocabulary",
        words,
    ]
    input_lists = {"Composer Glyphs": uuid.uuid4().hex}
    stage.setdefault("lists", {})[input_lists["Composer Glyphs"]] = [
        "Composer Glyphs",
        [chr(code) for code in range(32, 127)],
    ]

    sprite = build_full_sprite(
        words,
        weights,
        generation_length,
        temperature,
        dimensions,
        feedforward,
        context_length,
        heads,
        layer_count,
        broadcast_ids["Thinking"],
        response_id,
        broadcast_ids["Clear Text"],
        broadcast_ids["Draw Word"],
        broadcast_ids["Submit Prompt"],
        broadcast_ids["First Token"],
        broadcast_ids["Token Started"],
        input_variables,
        shared_variables,
        shared_lists,
    )
    ai_cursor, cursor_dot_assets = _build_ai_cursor(
        broadcast_ids, shared_variables
    )
    text_engine, text_assets = _build_text_engine(
        words, broadcast_ids, shared_variables, shared_lists
    )
    composer, composer_text_engine, composer_cursor, composer_assets = (
        _build_composer(
            broadcast_ids,
            {**shared_variables, **input_variables},
            input_lists,
        )
    )
    thinking_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="92" height="18" '
        'viewBox="0 0 92 18"><text x="2" y="14" fill="#ececf1" '
        'font-family="monospace" font-size="12">Thinking...</text></svg>'
    ).encode("utf-8")
    thinking, thinking_assets = _svg_target(
        "Thinking animation", thinking_svg, 92, 18, -110, 100, 8
    )
    thinking["visible"] = False
    thinking_start = BlockBuilder(thinking["blocks"], shared_variables, {})
    thinking_start.add(
        "event_whenbroadcastreceived",
        fields={
            "BROADCAST_OPTION": [
                "Thinking",
                broadcast_ids["Thinking"],
            ]
        },
        top_level=True,
    )
    thinking_start.add("looks_setsizeto", inputs={"SIZE": number(100)})
    thinking_start.add(
        "motion_gotoxy",
        inputs={
            "X": operator(
                "operator_add",
                variable("Text Cursor X", shared_variables),
                number(46),
            ),
            "Y": variable("Text Cursor Y", shared_variables),
        },
    )
    thinking_start.add("looks_show")
    _add_broadcast_receiver(thinking, "Response", response_id, "looks_hide")
    _add_broadcast_receiver(
        thinking, "First Token", broadcast_ids["First Token"], "looks_hide"
    )
    _add_flag_receiver(thinking, "looks_hide")
    prompt_hint, hint_assets = _build_prompt_hint(broadcast_ids)
    composer_assets.update(hint_assets)
    composer_assets.update(cursor_dot_assets)
    composer_assets.update(thinking_assets)
    project = {
        "targets": [
            stage,
            prompt_hint,
            composer,
            composer_cursor,
            sprite,
            text_engine,
            composer_text_engine,
            ai_cursor,
            thinking,
        ],
        "monitors": [],
        "extensions": [],
        "meta": {
            "semver": "3.0.0",
            "vm": ui_concept.get("meta", {}).get("vm", "0.2.0"),
            "agent": "Basalt Labs Scratch exporter",
            "name": "Basalt 1 Story",
            "description": (
                "An independently developed decoder-only Transformer trained "
                f"on TinyStories. This Scratch projection retains {layer_count} "
                f"layers, {heads} attention heads, and a {context_length}-token "
                f"context, using {dimensions} channels, a {feedforward}-unit "
                f"feed-forward layer, {len(words)} vocabulary tokens, and "
                f"signed {WEIGHT_QUANTIZATION_BITS}-bit quantized weights to "
                "fit Scratch's project-size limit."
            ),
        },
    }
    text_assets.update(composer_assets)
    return project, text_assets


def write_sb3(
    project: dict,
    output_path: Path,
    asset_files: dict[str, bytes] | None = None,
) -> None:
    asset_files = asset_files or {}
    for target in project["targets"]:
        for list_id, list_data in target["lists"].items():
            if not isinstance(list_data, list) or len(list_data) != 2:
                raise ValueError(
                    f"Scratch list {list_id!r} must be [name, contents]."
                )
            if len(list_data[1]) > 200_000:
                raise ValueError(
                    f"Scratch list {list_data[0]!r} exceeds Scratch's "
                    "200,000-item limit."
                )
    project_json = json.dumps(
        project, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    if len(project_json) > MAX_PROJECT_JSON_BYTES:
        raise ValueError(
            f"Uncompressed project.json is {len(project_json):,} bytes, above "
            f"the safe {MAX_PROJECT_JSON_BYTES:,}-byte Scratch save limit. "
            "Reduce --dimensions, --feedforward, or --max-tokens."
        )
    default_backdrop = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360">'
        '<rect width="480" height="360" fill="#ffffff"/></svg>'
    ).encode("utf-8")
    default_sprite = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48">'
        '<circle cx="24" cy="24" r="20" fill="#4c97ff"/></svg>'
    ).encode("utf-8")
    default_assets = {
        f"{hashlib.md5(data).hexdigest()}.svg": data
        for data in (default_backdrop, default_sprite)
    }
    project_assets: dict[str, bytes] = {}
    for target in project["targets"]:
        for asset in target.get("costumes", []) + target.get("sounds", []):
            filename = asset["md5ext"]
            data = asset_files.get(filename, default_assets.get(filename))
            if data is None:
                raise FileNotFoundError(
                    f"Project asset {filename!r} was not included by the UI project."
                )
            if hashlib.md5(data).hexdigest() != asset["assetId"]:
                raise ValueError(f"Project asset checksum mismatch: {filename}")
            project_assets[filename] = data
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as sb3:
        sb3.writestr("project.json", project_json)
        for filename, data in project_assets.items():
            sb3.writestr(filename, data)
    with zipfile.ZipFile(output_path) as sb3:
        corrupt_member = sb3.testzip()
        if corrupt_member is not None:
            raise OSError(f"Corrupt SB3 archive member: {corrupt_member}")
        if "project.json" not in sb3.namelist():
            raise OSError("SB3 archive is missing project.json.")
        archived_project = json.loads(sb3.read("project.json"))
        if archived_project.get("meta", {}).get("semver") != "3.0.0":
            raise OSError("Generated project is not a Scratch 3 project.")
        if sb3.getinfo("project.json").file_size > MAX_PROJECT_JSON_BYTES:
            raise OSError("Generated project.json exceeds the Scratch save limit.")
        missing_assets = set(project_assets) - set(sb3.namelist())
        if missing_assets:
            raise OSError(
                "Generated SB3 is missing assets: "
                + ", ".join(sorted(missing_assets))
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export Basalt 1 Story as a native Scratch story-generation project."
        )
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("tinygpt.pt"))
    parser.add_argument("--vocab", type=Path, default=Path("vocab.json"))
    parser.add_argument("--ui-project", type=Path, default=Path("Basalt-1 UI.sb3"))
    parser.add_argument("--output", type=Path, default=Path("tinygpt_scratch_demo.sb3"))
    parser.add_argument("--max-tokens", type=int, default=1080)
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Optional TinyStories text file for frequency-ranked vocabulary selection.",
    )
    parser.add_argument("--dimensions", type=int, default=80)
    parser.add_argument("--feedforward", type=int, default=256)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--generation-length", type=int, default=100)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature matching generate.py; use 0 for faster greedy decoding.",
    )
    args = parser.parse_args()
    if args.max_tokens < 3:
        parser.error("--max-tokens must include <PAD>, <UNK>, and a word (at least 3).")
    if args.dimensions < 8 or args.dimensions % 8:
        parser.error("--dimensions must be a positive multiple of 8.")
    if args.feedforward < 1:
        parser.error("--feedforward must be positive.")
    if not 1 <= args.context_length <= 128:
        parser.error("--context-length must be between 1 and 128.")
    if not 1 <= args.generation_length <= 128:
        parser.error("--generation-length must be between 1 and 128.")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be a finite non-negative number.")
    return args


def main() -> None:
    args = parse_args()
    ui_concept, ui_assets = load_ui_concept(args.ui_project)
    words, weights, heads, layers = project_checkpoint_weights(
        args.checkpoint,
        args.vocab,
        args.max_tokens,
        args.dimensions,
        args.feedforward,
        args.context_length,
        args.dataset,
    )
    project, text_assets = build_full_project(
        words,
        weights,
        args.generation_length,
        args.temperature,
        args.dimensions,
        args.feedforward,
        args.context_length,
        heads,
        layers,
        ui_concept,
    )
    ui_assets.update(text_assets)
    write_sb3(project, args.output, ui_assets)
    print(
        f"Created {args.output} with {layers} layers, {heads} heads, "
        f"{args.dimensions} channels, {args.feedforward} FFN units, "
        f"{len(words)} vocabulary tokens, {args.generation_length} generated tokens, "
        f"and temperature {args.temperature}."
    )
    print(
        f"Retained {layers} layers, {heads} heads, and a "
        f"{args.context_length}-token context. "
        f"Weights use per-tensor signed {WEIGHT_QUANTIZATION_BITS}-bit quantization; "
        "width, feed-forward "
        "size, and vocabulary are reduced to fit Scratch's 4.5 MB project limit."
    )
    if args.dataset:
        print("Vocabulary selection uses corpus token frequency.")
    else:
        print(
            "No dataset was supplied; vocabulary selection uses the checkpoint's "
            "existing token-ID order."
        )


if __name__ == "__main__":
    main()
