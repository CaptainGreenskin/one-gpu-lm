"""Place file-level attributions alongside their exact source revision in a release payload."""
import re
from pathlib import PurePosixPath

from one_gpu_lm.models.modelscope_readback import file_path


def payload_paths(entries, reviewed_sources):
    """Map private inventory names to accepted payload names, preserving their values."""
    revisions = {
        (repo.replace('/', '--'), record['revision'])
        for repo, source in reviewed_sources.items()
        for record in source['revisions']
    }
    mapped = {}
    destinations = set()
    for name, value in entries.items():
        path = file_path(name)
        if path.parts[0] == 'supplemental-file-attributions':
            if len(path.parts) < 4:
                raise ValueError('A supplemental attribution needs a source, revision and relative file name')
            repo, revision = path.parts[1:3]
            if ((repo, revision) not in revisions or not re.fullmatch('[0-9a-f]{40}', revision)
                    or path.suffix != '.txt'):
                raise ValueError('The file attribution must identify a reviewed source revision and text notice')
            path = PurePosixPath('training-source-notices', repo, revision, 'file-attributions', *path.parts[3:])
        key = path.as_posix()
        if key.casefold() in destinations:
            raise ValueError('Two entries would occupy the same release path')
        destinations.add(key.casefold())
        mapped[key] = value
    return mapped
