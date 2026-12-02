"""Use the original 48 development requests and the registered offline grader."""
import previous_retention_dev as runner


def configure(cfg):
    if cfg["design"]["requests"] != {"086": 48}:
        raise ValueError("Expected the registered single-pass adapter and all 48 development tasks")
    runner.MODEL = "086"


def generate(cfg):
    configure(cfg)
    runner.generate(cfg)


def grade(cfg):
    configure(cfg)
    runner.grade(cfg)


def private_answers(cfg):
    configure(cfg)
    return runner.private_answers(cfg)
