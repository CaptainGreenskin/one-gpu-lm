"""Run the restored candidate through the fixed same-budget function evaluation."""
import previous_retention_dev as runner


def select(config):
    if config['design']['requests']!={'098':48}:
        raise ValueError('Require one budgeted answer to each of the 48 registered requests')
    runner.MODEL='098'


def generate(config):
    select(config)
    runner.generate(config)


def grade(config):
    select(config)
    runner.grade(config)


def private_answers(config):
    select(config)
    return runner.private_answers(config)
