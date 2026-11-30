"""
GRPO training loop wrapper.

Uses processing_class (TRL >= 0.9 naming) instead of the deprecated tokenizer
parameter so the tokenizer is correctly wired into the generation pipeline.
"""

from trl import GRPOTrainer
from transformers import EarlyStoppingCallback


def run_training(model, tokenizer, train_dataset, reward_funcs, training_args,
                 eval_dataset=None, trainer_cls=GRPOTrainer, **trainer_kwargs):
    print(f"Initializing {trainer_cls.__name__}...")
    trainer = trainer_cls(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
        **trainer_kwargs,
    )
    print("Starting training loop...")
    trainer.train()
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)
    print(f"Model saved to {training_args.output_dir}")
    return trainer
