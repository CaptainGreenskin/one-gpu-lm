"""Run the one-call development protocol for the controlled retention comparison."""
import previous_retention_dev as runner


def select(cfg):
    if cfg['design']['requests'] != {'095':48}:
        raise ValueError('Require all 48 registered candidate requests')
    runner.MODEL = '095'


def generate(cfg):
    select(cfg)
    runner.generate(cfg)


def grade(cfg):
    select(cfg)
    runner.grade(cfg)


def private_answers(cfg):
    select(cfg)
    return runner.private_answers(cfg)
