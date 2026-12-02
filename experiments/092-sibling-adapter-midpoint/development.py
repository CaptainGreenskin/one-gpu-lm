"""Evaluate the single composed adapter under the original function serving protocol."""
import previous_retention_dev as runner


def configure(cfg):
    if cfg['design']['requests'] != {'092': 48}:
        raise ValueError('Require the registered 48 single-response development requests')
    runner.MODEL = '092'


def generate(cfg):
    configure(cfg)
    runner.generate(cfg)


def grade(cfg):
    configure(cfg)
    runner.grade(cfg)


def private_answers(cfg):
    configure(cfg)
    return runner.private_answers(cfg)
