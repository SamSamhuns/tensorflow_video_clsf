"""Run from the project home directory: python -m unittest discover tests"""
import os
import tempfile
import unittest

import numpy as np

from utils.common import load_clip


class TestLoadClip(unittest.TestCase):
    def test_clip_is_cut_or_padded_to_max_frames(self):
        """train.py and test.py must get the same number of frames for each video"""
        for n_frames in (1, 3, 5):
            with self.subTest(n_frames=n_frames), tempfile.TemporaryDirectory() as tmp_dir:
                path = os.path.join(tmp_dir, "clip.npz")
                np.savez(path, arr=np.full((n_frames, 6, 8, 3), 10, dtype="uint8"))
                clip = load_clip(path, 3, 4, lambda frame: frame + 1)
                self.assertEqual(clip.shape, (3, 4, 4, 3))
                expected = [11 if i < n_frames else 1 for i in range(3)]
                self.assertEqual(clip[:, 0, 0, 0].tolist(), expected)


if __name__ == "__main__":
    unittest.main()
