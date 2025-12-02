from typing import TYPE_CHECKING, Optional

from ...data import CoLaRDataCollator, get_dataset, get_template_and_fix_tokenizer
from ...extras.logging import get_logger
from ...model import load_model, load_tokenizer
from ...extras.ploting import plot_loss
from ..trainer_utils import create_modelcard_and_push
from .trainer import CustomCoLaRTrainer


if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback
    from ...hparams import DataArguments, FinetuningArguments, ModelArguments


logger = get_logger(__name__)


def run_colar(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    # template kept for consistency; not strictly required for CoLaR
    _ = get_template_and_fix_tokenizer(tokenizer, data_args)

    dataset_module = get_dataset(_, model_args, data_args, training_args, stage="colar", **tokenizer_module)
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)

    # Provide template / tokenizer / processor to enable multimodal batching
    data_collator = CoLaRDataCollator(
        template=_,
        processor=tokenizer_module.get("processor", None),
        tokenizer=tokenizer,
    )

    trainer = CustomCoLaRTrainer(
        model=model,
        args=training_args,
        finetuning_args=finetuning_args,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
        **dataset_module,
    )

    if training_args.do_train:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        if trainer.is_world_process_zero() and finetuning_args.plot_loss:
            keys = ["loss"]
            if isinstance(dataset_module.get("eval_dataset"), dict):
                keys += sum([[f"eval_{key}_loss"] for key in dataset_module["eval_dataset"].keys()], [])
            else:
                keys += ["eval_loss"]
            plot_loss(training_args.output_dir, keys=keys)

    if training_args.do_eval:
        metrics = trainer.evaluate(metric_key_prefix="eval")
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    create_modelcard_and_push(trainer, model_args, data_args, training_args, finetuning_args)


