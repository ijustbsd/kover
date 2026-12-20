"""Pack only the deployable viewer. Check archive integrity and relative paths."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path(__file__).resolve().parents[2]
docs=root/'docs'
files=['.nojekyll','index.html','app.js','style.css','ornament.svg','preview.mp4',
       'assets/table.jpg','assets/thumb.jpg','assets/pieces.webp','assets/puzzle.js',
       'assets/outlines.js','assets/options.js']
out=root/'analysis'/'results'/'kover-pages.zip'
with ZipFile(out,'w',compression=ZIP_DEFLATED) as f:
    for name in files:f.write(docs/name,'docs/'+name)
with ZipFile(out) as f:
    assert f.testzip() is None and len(f.namelist())==len(files)
    assert all(f.read('docs/'+name)==(docs/name).read_bytes() for name in files)
print(out.name,len(files),out.stat().st_size)
