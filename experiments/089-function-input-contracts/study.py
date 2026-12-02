"""Change only the request wording. Preserve the original generated-program and native-grading procedure."""
import json


GENERAL = ("The caller passes exactly one JSON value to solve. If that value is an object, "
           "read its named fields from it. If it is an array or scalar, use the value directly.")


def prompt(original, arm, declared_keys=()):
    if arm == "original":
        return original
    if arm == "general":
        return original + "\n\n" + GENERAL
    if arm == "declared":
        keys = sorted(declared_keys)
        if not keys or len(keys) != len(set(keys)) or not all(isinstance(key,str) and key for key in keys):
            raise ValueError("Require the input fields supplied by the task author")
        return original + "\n\n" + GENERAL + " For this task, data is an object with these top-level keys: " + json.dumps(keys) + "."
    raise ValueError("Unknown input-contract condition")


def configure(cfg):
    import aligned_study

    def select(config):
        if config["design"]["requests"] != {"088":28}:
            raise ValueError("Run both registered conditions on every training problem")
        aligned_study.generation.MODELS = ("088",)
        aligned_study.generation.expected_tasks = lambda tasks, model: tasks
        aligned_study.generation.key = lambda model, slot: f"contract089-{model}-{slot:03d}"
        return "088"

    select(cfg)
    aligned_study.configure = select
    return aligned_study


def generate(cfg):
    configure(cfg).generate(cfg)


def grade(cfg):
    configure(cfg).grade(cfg)


def private_answers(cfg):
    return configure(cfg).private_answers(cfg)
