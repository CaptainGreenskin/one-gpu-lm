"""Use the unchanged 079 yield definition on the admitted JS and C++ training modules."""
import csv
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('native_079_yield',ROOT.parent/'079-native-error-collection'/'report.py')
original=importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


def check():
    design=json.loads((ROOT/'design.json').read_text())
    assert design['languages']=={'cpp':9,'javascript':8} and design['requests']=={'065':17}
    assert design['verified_native_cases']==137 and design['credits_per_task']==1
    for p in ROOT.glob('results/*/samples.csv'):
        with p.open(newline='') as stream:
            groups=original.summarize(list(csv.DictReader(stream)),design)
        measured=json.loads((p.parent/'summary.json').read_text())
        assert measured['groups']==groups and measured['new_model_calls']==17 and measured['native_replays']==34
        assert measured['optimizer_updates']==measured['official_final_accesses']==0


if __name__=='__main__':
    check()
    print('Verified the multilingual training collection and available measured yields.')
