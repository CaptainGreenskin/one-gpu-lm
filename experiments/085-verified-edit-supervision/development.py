"""Exercise the registered 085 checkpoint through the same single-turn development runner."""
import previous_retention_dev as previous


def configure(cfg):
    if cfg['design']['requests']!={'085':48}:
        raise ValueError('Require all 48 registered development requests')
    previous.MODEL='085'


def generate(cfg):
    configure(cfg)
    previous.generate(cfg)


def grade(cfg):
    configure(cfg)
    previous.grade(cfg)


def private_answers(cfg):
    configure(cfg)
    return previous.private_answers(cfg)
