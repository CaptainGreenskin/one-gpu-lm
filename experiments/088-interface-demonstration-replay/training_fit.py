"""Use the original single-call serving prompt to regenerate familiar training programs."""


def configure(config):
    import aligned_study

    def model_for(cfg):
        design = cfg["design"]
        model = design["model"]
        expected = {"085": 12, "088": 14}
        if model not in expected or design["requests"] != {model: expected[model]}:
            raise ValueError("Require the fixed training-only cohort for this adapter")
        aligned_study.generation.MODELS = (model,)
        aligned_study.generation.key = lambda name, slot: f"fit088-{name}-{slot:03d}"
        aligned_study.generation.expected_tasks = lambda tasks, name: tasks
        return model

    model_for(config)
    aligned_study.configure = model_for
    return aligned_study


def generate(cfg):
    configure(cfg).generate(cfg)


def grade(cfg):
    configure(cfg).grade(cfg)


def private_answers(cfg):
    return configure(cfg).private_answers(cfg)
