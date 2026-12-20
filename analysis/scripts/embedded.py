"""Keep the original JPEG thumbnails used for the initial contact review."""
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'analysis'/'intermediate'/'embedded'
out.mkdir(parents=True,exist_ok=True)
for path in sorted((root/'photos').glob('20261220_14*.jpg')):
    with path.open('rb') as f:
        data=f.read(65536)
    start=data.find(b'\xff\xd8',2)
    end=data.find(b'\xff\xd9',start)
    if start>=0 and end>start:
        (out/path.name).write_bytes(data[start:end+2])
