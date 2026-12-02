"""Run the 091 adapter on the 29 original training-side prompts, including comparison items."""
import aligned_study


def select(cfg):
    if cfg['design']['requests'] != {'091':29}:
        raise ValueError('Expected all registered training-side comparisons')
    generation = aligned_study.generation
    generation.MODELS = ('091',)
    generation.key = lambda model, slot: f'original091-{model}-{slot:03d}'
    generation.expected_tasks = lambda tasks, model: tasks
    return '091'


aligned_study.configure = select
generate = aligned_study.generate
grade = aligned_study.grade
private_answers = aligned_study.private_answers
