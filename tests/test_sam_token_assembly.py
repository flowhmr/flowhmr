"""SAM token assembly and storage checks without model weights."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from flowhmr.pipeline.v2m_inference import StageName, V2MInferenceEngine
from flowhmr.utils import lite_sam_infer
from flowhmr.utils.perception_options import camera_cache_suffixes
from flowhmr.utils.runtime_video_processing import VideoProcessor
from flowhmr.utils.video_cache import video_output_name

with patch.dict(sys.modules, sam_3d_body=Mock()):
    from flowhmr.utils.runtime_sam_features import Sam3DTokenExtractor


class SamTokenAssemblyTest(unittest.TestCase):
    def test_video_keeps_frame_order_and_progress_across_short_last_chunk(self):
        extractor = object.__new__(Sam3DTokenExtractor)
        extractor._get_total_frames = lambda path: 10
        expected = torch.arange(60, dtype=torch.float32).reshape(10, 6)
        extractor.extract_frames = Mock(side_effect=expected.split(4))
        cap = Mock()
        cap.read.return_value = (True, np.zeros((2, 2, 3), dtype=np.uint8))
        progress = Mock()
        with patch("cv2.VideoCapture", return_value=cap):
            actual = extractor.extract_video_tokens(
                "clip.mp4", bbox_xyxy=torch.zeros(10, 4), K_all=torch.zeros(10, 3, 3),
                frame_batch_size=4, token_dim=5, max_frames=10, progress_cb=progress,
            )
        self.assertTrue(torch.equal(actual, expected[:, :5]))
        self.assertTrue(actual.is_contiguous())
        self.assertEqual([c.args[1] for c in progress.call_args_list], [0, 4, 8, 10, 10])

    def test_single_chunk_needs_no_copy(self):
        extractor = object.__new__(Sam3DTokenExtractor)
        extractor.estimator = Mock()
        extractor._body_tokens, extractor._hand_tokens = [], []
        extractor.use_gpu_preprocess = True
        tokens = torch.randn(5, 3072)
        for size in (5, 3):
            with patch.object(lite_sam_infer, "extract_tokens", side_effect=tokens.split(size)):
                actual = extractor.extract_frames(
                    [None] * 5, torch.zeros(5, 4), torch.zeros(5, 3, 3), frame_batch_size=size,
                )
            self.assertTrue(torch.equal(tokens, actual))
            if size == 5:
                self.assertEqual(tokens.data_ptr(), actual.data_ptr())

    def test_saved_tokens_exclude_storage_before_track(self):
        class SamDone(Exception):
            pass

        def on_progress(stage, percent, message):
            if stage == StageName.FEATURE_EXTRACT and percent == 100:
                raise SamDone

        proc = Mock(backend="yolox")
        proc.transcode.return_value = "clip.mp4"
        proc.compute_camera_K.return_value = (torch.eye(3).repeat(9, 1, 1), None)
        tokens = torch.randn(9, 3072)
        sam = Mock()
        sam.extract_video_tokens.return_value = tokens
        engine = V2MInferenceEngine(None, proc, sam, None, None, None, torch.device("cpu"))
        meta = SimpleNamespace(height=32, width=32, total_frames=9)
        with TemporaryDirectory() as tmp, patch.object(VideoProcessor, "get_video_meta", return_value=meta):
            video = Path(tmp) / "clip.mp4"
            video.touch()
            folder = Path(tmp) / video_output_name(video, tmp)
            np.savez(folder / "clip_bbox.npz", bbox=np.ones((3, 4)), start_end=[6, 8])
            with self.assertRaises(SamDone):
                engine.process_video(video, tmp, static_camera=True, progress_callback=on_progress)
            path = folder / ("clip_" + camera_cache_suffixes("static")[1])
            saved = torch.load(path, map_location="cpu", weights_only=True)
        self.assertTrue(torch.equal(saved, tokens[6:]))
        self.assertEqual(saved.untyped_storage().nbytes(), saved.numel() * saved.element_size())
