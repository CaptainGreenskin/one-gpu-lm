"""Evaluate the final 091 adapter using the unchanged single-function serving protocol."""
import previous_retention_dev as runner


def configure(cfg):
    if cfg['design']['requests'] != {'091':48}:
        raise ValueError('Expected the full registered function development panel')
    runner.MODEL = '091'


def generate(cfg):
    configure(cfg)
    runner.generate(cfg)


def grade(cfg):
    configure(cfg)
    runner.grade(cfg)


def private_answers(cfg):
    configure(cfg)
    return runner.private_answers(cfg)
