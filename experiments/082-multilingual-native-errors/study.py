"""Apply the original training-only error protocol to a separate pair of source trees."""
import error_study_079 as original
from error_study_079 import extract_code, generation, identity_digest, sha256


def configure():
    generation.MODELS = ('065',)
    generation.key = lambda model, slot: f'multilingual-082-{model}-{slot:03d}'


original.configure = configure
generate = original.generate
grade = original.grade
controls = original.controls
