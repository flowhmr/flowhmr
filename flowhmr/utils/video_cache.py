"""Keep batch inference results and intermediate files tied to their source video."""
import hashlib
import os
from pathlib import Path


def video_output_name(video, output_dir) -> str:
    """Reserve a per-video directory, keeping the original stem when available."""
    stem = os.path.splitext(os.path.basename(video))[0]
    digest = hashlib.sha256()
    with open(video, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    key = digest.hexdigest()

    def matches(folder):
        # An unmarked legacy cache may belong to another video.
        marker = folder / ".source.sha256"
        return marker.is_file() and marker.read_bytes().strip() == key.encode("ascii")

    root = Path(output_dir)
    alternate = f"{stem}-{key[:12]}"
    # Keep reusing a matching cache even if the original <stem> directory was removed.
    if matches(root / alternate):
        return alternate
    for name in (stem, alternate):
        folder = root / name
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            if not matches(folder):
                continue
        else:
            (folder / ".source.sha256").write_text(key + "\n", encoding="ascii")
            if name != stem:
                print(f"  [cache] {stem} is already in use or unverified, using {folder}")
        return name
    raise FileExistsError(f"Cannot safely reuse the output directory for {video}: {root / alternate}")
