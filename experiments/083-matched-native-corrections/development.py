"""Exercise either registered 083 adapter through the unchanged 080 development runner."""
import previous_retention_dev as previous


def configure(config):
    requests=config['design']['requests']
    if len(requests)!=1 or set(requests)-{'083','083ref'} or next(iter(requests.values()))!=48:
        raise ValueError('Require one complete, registered matched arm')
    model=next(iter(requests))
    previous.MODEL=model
    previous.configure()
    return model


def generate(config):
    configure(config)
    previous.generate(config)


def grade(config):
    configure(config)
    previous.grade(config)


def private_answers(config):
    configure(config)
    return previous.private_answers(config)
