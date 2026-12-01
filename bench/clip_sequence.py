"""Read adjacent four-second chunks without repeating or skipping source actions."""
import json

def read_sequence(archive, match_id, start_chunk, chunks):
    if chunks < 1:
        raise ValueError('Need at least one source chunk')
    videos, actions, stems = [], [], []
    first = None
    for chunk in range(start_chunk, start_chunk + chunks):
        stem = f'{match_id}_c{chunk:05d}'
        meta = json.loads(archive.extractfile(stem + '.meta.json').read())
        if meta['match_id'] != match_id or meta['chunk'] != chunk:
            raise ValueError('Source chunk metadata does not match requested sequence')
        identity = (meta['players'], meta['stage'])
        if first is not None and identity != first:
            raise ValueError('Players or stage changed between source chunks')
        first = identity
        rows = archive.extractfile(stem + '.p0.jsonl').read().splitlines()
        if len(rows) != 240:
            raise ValueError('Expected 240 action rows in each four-second chunk')
        videos.append(archive.extractfile(stem + '.p0.mp4').read())
        actions.extend(rows)
        stems.append(stem)
    return videos, actions, stems
