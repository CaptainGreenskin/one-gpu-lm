"""Run the original and generic prompt on the reserved list-input training controls."""


def configured(cfg):
    import aligned_study

    def select(config):
        if config["design"]["requests"] != {"088":30}:
            raise ValueError("Expect two answers on each of fifteen list-input controls")
        aligned_study.generation.MODELS = ("088",)
        aligned_study.generation.expected_tasks = lambda tasks, model: tasks
        aligned_study.generation.key = lambda model, slot: f"list089-{model}-{slot:03d}"
        return "088"

    select(cfg)
    aligned_study.configure = select
    return aligned_study


def generate(cfg):
    configured(cfg).generate(cfg)


def grade(cfg):
    configured(cfg).grade(cfg)


def private_answers(cfg):
    return configured(cfg).private_answers(cfg)
