#!/usr/bin/env python3
"""Export a small, interactive Scratch attention demo from a TinyGPT checkpoint.

This is intentionally a toy reduction, not a faithful port of TinyGPT: the
Scratch project keeps a small slice of the token embeddings and implements
single-query scaled dot-product attention over those embeddings. It omits the
Transformer's learned projections, feed-forward layers, and most vocabulary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class Literal:
    value: str | int | float
    scratch_type: int


@dataclass
class Expression:
    opcode: str
    inputs: dict[str, object] = field(default_factory=dict)
    fields: dict[str, list[str | None]] = field(default_factory=dict)


@dataclass
class Substack:
    first_block: str | None


class BlockBuilder:
    """Build a Scratch block stack and its nested reporter blocks."""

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
        return uuid.uuid4().hex

    def _input(self, value: object, parent: str) -> list:
        if isinstance(value, Literal):
            return [1, [value.scratch_type, str(value.value)]]
        if isinstance(value, Expression):
            return [2, self._expression(value, parent)]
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
            "shadow": False,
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
        self, condition: object, body: Callable[["BlockBuilder"], None]
    ) -> None:
        block_id = self.add(
            "control_if", inputs={"CONDITION": condition}
        )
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
    words: list[str], vectors: list[list[float]]
) -> dict:
    variable_names = [
        "Prompt word",
        "Output",
        "Done",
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
        lists["Vocabulary"]: ["Vocabulary", words, False],
        lists["Embedding weights"]: [
            "Embedding weights",
            [round(value, 6) for vector in vectors for value in vector],
            False,
        ],
        lists["History"]: ["History", [], False],
        lists["Scores"]: ["Scores", [], False],
        lists["Context"]: ["Context", [], False],
    }

    b = BlockBuilder(blocks, variables, lists)
    b.add("event_whenflagclicked", top_level=True)
    b.delete_all("History")
    b.delete_all("Scores")
    b.delete_all("Context")
    b.set_variable("Output", text(""))
    b.set_variable("Done", number(0))

    def read_prompt_word(body: BlockBuilder) -> None:
        body.add(
            "sensing_askandwait",
            inputs={
                "QUESTION": text(
                    "Enter a prompt word (blank to finish; up to 8 words):"
                )
            },
        )
        body.set_variable("Prompt word", Expression("sensing_answer"))

        def finish_prompt(body2: BlockBuilder) -> None:
            body2.set_variable("Done", number(1))

        body.conditional(
            Expression(
                "operator_equals",
                inputs={
                    "OPERAND1": variable("Prompt word", variables),
                    "OPERAND2": text(""),
                },
            ),
            finish_prompt,
        )

        def use_prompt_word(body2: BlockBuilder) -> None:
            body2.set_variable(
                "Current token",
                Expression(
                    "data_itemnumoflist",
                    inputs={"ITEM": variable("Prompt word", variables)},
                    fields={"LIST": ["Vocabulary", lists["Vocabulary"]]},
                ),
            )

            def use_unknown_token(body3: BlockBuilder) -> None:
                body3.set_variable("Current token", number(1))

            body2.conditional(
                Expression(
                    "operator_lt",
                    inputs={
                        "OPERAND1": variable("Current token", variables),
                        "OPERAND2": number(1),
                    },
                ),
                use_unknown_token,
            )
            body2.add_to_list("History", variable("Current token", variables))

            def start_output(body3: BlockBuilder) -> None:
                body3.set_variable("Output", variable("Prompt word", variables))

            def append_output(body3: BlockBuilder) -> None:
                body3.set_variable(
                    "Output",
                    Expression(
                        "operator_join",
                        inputs={
                            "STRING1": variable("Output", variables),
                            "STRING2": Expression(
                                "operator_join",
                                inputs={
                                    "STRING1": text(" "),
                                    "STRING2": variable("Prompt word", variables),
                                },
                            ),
                        },
                    ),
                )

            body2.conditional(
                Expression(
                    "operator_equals",
                    inputs={
                        "OPERAND1": list_length("History", lists),
                        "OPERAND2": number(1),
                    },
                ),
                start_output,
            )
            # For later words, append unless this was the first token.
            body2.conditional(
                Expression(
                    "operator_gt",
                    inputs={
                        "OPERAND1": list_length("History", lists),
                        "OPERAND2": number(1),
                    },
                ),
                append_output,
            )

            def stop_at_limit(body3: BlockBuilder) -> None:
                body3.set_variable("Done", number(1))

            body2.conditional(
                Expression(
                    "operator_not",
                    inputs={
                        "OPERAND": Expression(
                            "operator_lt",
                            inputs={
                                "OPERAND1": list_length("History", lists),
                                "OPERAND2": number(8),
                            },
                        )
                    },
                ),
                stop_at_limit,
            )

        body.conditional(
            Expression(
                "operator_not",
                inputs={
                    "OPERAND": Expression(
                        "operator_equals",
                        inputs={
                            "OPERAND1": variable("Prompt word", variables),
                            "OPERAND2": text(""),
                        },
                    )
                },
            ),
            use_prompt_word,
        )

    b.repeat_until(
        Expression(
            "operator_equals",
            inputs={
                "OPERAND1": variable("Done", variables),
                "OPERAND2": number(1),
            },
        ),
        read_prompt_word,
    )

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
    b.set_variable("Best token", number(1))
    b.set_variable("Candidate", number(1))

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

    b.repeat(list_length("Vocabulary", lists), score_candidate)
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
    b.add("looks_say", inputs={"MESSAGE": variable("Output", variables)})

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


def build_project(words: list[str], vectors: list[list[float]]) -> dict:
    if not words or len(words) != len(vectors):
        raise ValueError("Words and embedding vectors must have equal non-zero size.")
    dimensions = len(vectors[0])
    if dimensions < 1 or any(len(vector) != dimensions for vector in vectors):
        raise ValueError("All embedding vectors must have the same non-zero size.")
    sprite = build_sprite(words, vectors)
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


def write_sb3(project: dict, output_path: Path) -> None:
    project_json = json.dumps(
        project, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as sb3:
        sb3.writestr("project.json", project_json)
        sb3.writestr(
            project["targets"][0]["costumes"][0]["md5ext"],
            '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360">'
            '<rect width="480" height="360" fill="#ffffff"/></svg>',
        )
        sprite = project["targets"][1]
        costume = sprite["costumes"][0]
        sb3.writestr(
            f'{costume["md5ext"]}',
            '<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48">'
            '<circle cx="24" cy="24" r="20" fill="#4c97ff"/></svg>',
        )
    with zipfile.ZipFile(output_path) as sb3:
        corrupt_member = sb3.testzip()
        if corrupt_member is not None:
            raise OSError(f"Corrupt SB3 archive member: {corrupt_member}")
        if "project.json" not in sb3.namelist():
            raise OSError("SB3 archive is missing project.json.")
        archived_project = json.loads(sb3.read("project.json"))
        if archived_project.get("meta", {}).get("semver") != "3.0.0":
            raise OSError("Generated project is not a Scratch 3 project.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a tiny, interactive attention demo as a Scratch .sb3."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("tinygpt.pt"))
    parser.add_argument("--vocab", type=Path, default=Path("vocab.json"))
    parser.add_argument("--output", type=Path, default=Path("tinygpt_scratch_demo.sb3"))
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--dimensions", type=int, default=4)
    args = parser.parse_args()
    if args.max_tokens < 2:
        parser.error("--max-tokens must be at least 2 (including <UNK>).")
    if args.dimensions < 1:
        parser.error("--dimensions must be positive.")
    return args


def main() -> None:
    args = parse_args()
    words, vectors = load_checkpoint(
        args.checkpoint, args.vocab, args.max_tokens, args.dimensions
    )
    project = build_project(words, vectors)
    write_sb3(project, args.output)
    print(
        f"Created {args.output} with {len(words)} vocabulary entries and "
        f"{len(vectors[0])} embedding dimensions."
    )
    print(
        "Note: the project predicts one token with embedding-only attention; "
        "it does not reproduce the full TinyGPT transformer."
    )


if __name__ == "__main__":
    main()
