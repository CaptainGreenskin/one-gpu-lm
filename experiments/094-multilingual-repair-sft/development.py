"""Evaluate the single final 094 checkpoint through the original serving path."""
import previous_retention_dev as runner


def select(cfg):
    if cfg['design']['requests'] != {'094':48}:
        raise ValueError('The complete registered development panel contains 48 one-call requests')
    runner.MODEL = '094'


def generate(cfg):
    select(cfg)
    runner.generate(cfg)


def grade(cfg):
    select(cfg)
    runner.grade(cfg)


def private_answers(cfg):
    select(cfg)
    return runner.private_answers(cfg)
