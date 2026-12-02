"""Score the registered candidate on the same development prompts as the two-pass control."""
import previous_retention_dev as runner


def configure(cfg):
    if cfg["design"]["requests"] != {"088": 48}:
        raise ValueError("Expected the registered candidate and all 48 development prompts")
    runner.MODEL = "088"


def generate(cfg):
    configure(cfg)
    runner.generate(cfg)


def grade(cfg):
    configure(cfg)
    runner.grade(cfg)


def private_answers(cfg):
    configure(cfg)
    return runner.private_answers(cfg)
