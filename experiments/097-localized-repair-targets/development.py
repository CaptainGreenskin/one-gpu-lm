"""Evaluate the restored 097 adapter on the existing single-call native development panel."""
import previous_retention_dev as runner


def select(config):
    if config['design']['requests'] != {'097': 48}:
        raise ValueError('Expected exactly one answer on each of the 48 registered inputs')
    runner.MODEL = '097'


def generate(config):
    select(config)
    runner.generate(config)


def grade(config):
    select(config)
    runner.grade(config)


def private_answers(config):
    select(config)
    return runner.private_answers(config)
