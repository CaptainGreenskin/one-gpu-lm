"""Grade the actual trained checkpoint on familiar source prompts with their original test harness."""


def original_grader(cfg):
    cohort=cfg['design']['cohort']
    count=cfg['design']['requests']
    if cohort=='local_edits':
        import source_probe
        if count!={'085':8}:
            raise ValueError('Expected the complete localized training cohort')
        source_probe.MODELS=('085',)
        return source_probe
    if cohort=='serving_errors' and count=={'085':7}:
        import aligned_study
        def select(config):
            if config['design']['requests']!={'085':7}:
                raise ValueError('Expected all measured partial training errors')
            aligned_study.generation.MODELS=('085',)
            aligned_study.generation.key=lambda model,slot:f'fit085-{model}-{slot:03d}'
            aligned_study.generation.expected_tasks=lambda tasks,model:tasks
            return '085'
        aligned_study.configure=select
        return aligned_study
    raise ValueError('Unknown registered training cohort')


def generate(cfg):
    original_grader(cfg).generate(cfg)


def grade(cfg):
    original_grader(cfg).grade(cfg)


def private_answers(cfg):
    harness=original_grader(cfg)
    if cfg['design']['cohort']=='local_edits':
        return harness.responses(cfg)
    return harness.private_answers(cfg)
