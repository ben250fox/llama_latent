from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ...extras import logging
from .processor_utils import DatasetProcessor


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer, ProcessorMixin
    from ..template import Template
    from ...hparams import DataArguments


logger = logging.get_logger(__name__)


@dataclass
class CoLaRDatasetProcessor(DatasetProcessor):
    r"""A lightweight processor for CoLaR-style datasets.

    Expected raw fields per example:
    - question: str
    - steps: str
    - answer: str
    Optional multimodal fields (reference mllm_demo):
    - images: list[str] | list[bytes] | list[dict] (paths/bytes/encoded)
    - videos: list[str] | list[list[str]] (paths or nested image frames)
    - audios: list[str] | list[numpy.ndarray]
    """

    template: "Template"
    tokenizer: "PreTrainedTokenizer"
    processor: "ProcessorMixin | None"
    data_args: "DataArguments"

    def preprocess_dataset(self, examples: dict[str, list[Any]]) -> dict[str, list[Any]]:
        model_inputs: dict[str, list[Any]] = {"question": [], "steps": [], "answer": [], "images": [], "videos": [], "audios": []}
        q_list = examples.get("question")
        s_list = examples.get("steps")
        a_list = examples.get("answer")
        img_list = examples.get("images", None)
        vid_list = examples.get("videos", None)
        aud_list = examples.get("audios", None)
        if q_list is None or s_list is None or a_list is None:
            raise ValueError("CoLaR dataset requires fields: `question`, `steps`, `answer`.")
        # Default empty mm lists if not provided
        if img_list is None:
            img_list = [[] for _ in range(len(q_list))]
        if vid_list is None:
            vid_list = [[] for _ in range(len(q_list))]
        if aud_list is None:
            aud_list = [[] for _ in range(len(q_list))]

        for q, s, a, imgs, vids, auds in zip(q_list, s_list, a_list, img_list, vid_list, aud_list):
            if not isinstance(q, str) or not isinstance(s, str) or not isinstance(a, str):
                logger.warning_rank0("Dropped invalid CoLaR example with non-string fields.")
                continue
            # Normalize modal fields to list
            imgs = imgs or []
            vids = vids or []
            auds = auds or []

            model_inputs["question"].append(q)
            model_inputs["steps"].append(s)
            model_inputs["answer"].append(a)
            model_inputs["images"].append(imgs)
            model_inputs["videos"].append(vids)
            model_inputs["audios"].append(auds)

        return model_inputs

    def print_data_example(self, example: dict[str, list[int]]) -> None:
        print("question:\n{}".format(example["question"]))
        print("steps:\n{}".format(example["steps"]))
        print("answer:\n{}".format(example["answer"]))
        if "images" in example or "videos" in example or "audios" in example:
            print("images:\n{}".format(example.get("images")))
            print("videos:\n{}".format(example.get("videos")))
            print("audios:\n{}".format(example.get("audios")))


