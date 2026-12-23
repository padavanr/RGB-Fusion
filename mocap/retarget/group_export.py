"""Transactional export of one FBX per character take in a shared scene."""
from pathlib import Path
import json
import uuid
from .worker import export_take, report


def publish_group(job, out):
    destination = Path(job['directory'])
    if destination.exists() or not destination.parent.is_dir():
        raise ValueError('Choose a new destination folder.')
    stage = destination.with_name('.rgbfusion-' + uuid.uuid4().hex)
    stage.mkdir()
    outputs = []
    timeline = []
    try:
        for index, character in enumerate(job['characters'], 1):
            if not character['takes']:
                raise ValueError('A selected character has no motion.')
            for t, take in enumerate(character['takes'], 1):
                name = f"{index:02d}-{character['stem']}-{t:02d}.fbx"
                if Path(name).name != name or any(k in name for k in ('/', chr(92), ':')):
                    raise ValueError('Invalid file name.')
                report(f"Exporting {index}/{len(job['characters'])} · {character['source_name']}")
                target = stage / name
                outputs.append(name)
                options = dict(character,format='fbx',include_mesh=job['include_mesh'],
                               experimental_postprocessing=job.get('experimental_postprocessing') is True)
                export_take(options,out,take,target)
                if not target.is_file() or target.stat().st_size==0:
                    raise RuntimeError('Missing character export.')
                timeline.append(dict(file=name, actor=character['actor'], character=character['source_name'],
                                     start_s=take['start'], frames=take['frames'], fps=take['fps']))
        if not timeline:
            raise ValueError('Select at least one character.')
        outputs.append('timing.json')
        (stage/'timing.json').write_text(json.dumps(timeline, ensure_ascii=False, indent=2, allow_nan=False),
                                         encoding='utf8')
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)
    except Exception:
        for name in outputs:
            (stage/name).unlink(missing_ok=True)
        if not any(stage.iterdir()):
            stage.rmdir()
        raise
    return dict(files=[str(destination/row['file']) for row in timeline])

