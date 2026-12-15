"""Check CLI cache and output isolation without loading inference models."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_v2m_demo_generation as cli


class VideoCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "output"
        output_patch = patch.object(cli, "OUTPUT_ROOT", str(self.output))
        output_patch.start()
        self.addCleanup(output_patch.stop)
        self.args = SimpleNamespace(overwrite=False, seed=0, cfg_scale=1, vggt_interval=1,
                                    static_camera=True, sam_chunk_size=16)
        self.engine = SimpleNamespace(postprocess=None, process_video=self.generate)

    @staticmethod
    def generate(video, root, **options):
        # Simulate the engine's file layout and transcode reuse.
        folder = Path(root) / options.get("output_name", video.stem)
        folder.mkdir(parents=True, exist_ok=True)
        cache = folder / f"{video.stem}_30fps.mp4"
        if not cache.exists():
            cache.write_bytes(video.read_bytes())
        (folder / f"{video.stem}_seed0_origin.npz").write_bytes(cache.read_bytes())

    def infer(self, video):
        return Path(cli.run_video(self.engine, video, self.args, "motion", variant_tag="motion_static"))

    def test_same_stem_keeps_both_videos_and_reuses_only_matching_cache(self):
        a, b = self.root / "a/clip.mp4", self.root / "b/clip.mp4"
        for video in (a, b):
            video.parent.mkdir()
            video.write_bytes(video.parent.name.encode())
        first = self.infer(a)
        second = self.infer(b)
        self.assertEqual(first, self.output / "clip/motion.npz")
        self.assertNotEqual(first.parent, second.parent)
        self.assertEqual(first.read_bytes(), b"a")
        self.assertEqual(second.read_bytes(), b"b")
        self.assertEqual(first.with_name("motion_static.npz").read_bytes(), b"a")

        cache = second.parent / "clip_30fps.mp4"
        cache.write_bytes(b"cached")
        self.assertEqual(self.infer(b), second)
        self.assertEqual(second.read_bytes(), b"cached")
        self.args.overwrite = True
        self.assertEqual(self.infer(b), second)
        self.assertEqual(second.read_bytes(), b"b")
        self.assertEqual((first.parent / cache.name).read_bytes(), b"a")

        first.parent.rename(self.output / "archived")
        self.assertEqual(self.infer(b), second)

    def test_same_stem_different_extensions_and_missing_marker(self):
        a, b = self.root / "clip.mp4", self.root / "clip.mov"
        a.write_bytes(b"one")
        b.write_bytes(b"two")
        first = self.infer(a)
        second = self.infer(b)
        self.assertNotEqual(first, second)
        (second.parent / ".source.sha256").unlink()
        self.args.overwrite = True
        with self.assertRaises(FileExistsError):
            self.infer(b)
        self.assertEqual(first.read_bytes(), b"one")
        self.assertEqual(second.read_bytes(), b"two")

    def test_replaced_video_and_legacy_cache(self):
        video = self.root / "clip.mov"
        legacy = self.output / "clip/clip_30fps.mp4"
        legacy.parent.mkdir(parents=True)
        legacy.write_bytes(b"unverified")
        video.write_bytes(b"old")
        first = self.infer(video)
        video.write_bytes(b"new")
        second = self.infer(video)
        self.assertEqual(first.read_bytes(), b"old")
        self.assertEqual(second.read_bytes(), b"new")
        self.assertEqual(legacy.read_bytes(), b"unverified")
