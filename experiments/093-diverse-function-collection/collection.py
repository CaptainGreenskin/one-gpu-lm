"""Run the frozen 091 or later registered checkpoint on a disjoint training family collection."""
import aligned_study


def select(cfg):
    design=cfg['design']
    model=design['collection_model']
    if design['requests']!={model:design['population']} or model not in design['adapter_files_sha256']:
        raise ValueError('Expected one frozen adapter and one request per enrolled case')
    generation=aligned_study.generation
    generation.MODELS=(model,)
    generation.key=lambda name,slot:f'distinct093-{name}-{slot:03d}'
    generation.expected_tasks=lambda tasks,name:tasks
    return model


aligned_study.configure=select
generate=aligned_study.generate
grade=aligned_study.grade
private_answers=aligned_study.private_answers
