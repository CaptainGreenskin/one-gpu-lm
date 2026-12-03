"""Score one answer from the restored 100 adapter on each fixed development input."""
import previous_retention_dev as runner


def configure(config):
    if config["design"]["requests"] != {"100": 48}:
        raise ValueError("Use one answer for each of the 48 enrolled development functions")
    runner.MODEL = "100"


def generate(config):
    configure(config)
    runner.generate(config)


def grade(config):
    configure(config)
    runner.grade(config)


def private_answers(config):
    configure(config)
    return runner.private_answers(config)
