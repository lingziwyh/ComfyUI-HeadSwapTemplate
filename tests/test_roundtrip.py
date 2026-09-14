import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PACK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACK.parent.parent))
spec = importlib.util.spec_from_file_location("headswap_template", PACK / "__init__.py")
hst = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hst)
import torch


class TemplateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.input_patch = patch.object(hst.folder_paths, "get_input_directory", return_value=self.temp.name)
        self.input_patch.start()
        self.addCleanup(self.input_patch.stop)
        self.latent = {
            "samples": hst.NestedTensor((torch.randn(1, 4, 2, 3, 3, dtype=torch.float16), torch.randn(1, 2, 7))),
            "noise_mask": hst.NestedTensor((torch.rand(1, 1, 2, 3, 3), torch.zeros(1, 1, 1))),
            "extra": {"tuple": (3, False, None)},
        }
        self.frames = torch.rand(5, 8, 8, 3)
        self.boxes = [[{"x": i, "y": 0, "width": 3, "height": 8}] for i in range(5)]

    def save(self):
        hst.HSTSaveTemplate().save("test", self.latent, self.frames, self.boxes, 4, 30, '{"order":"reverse"}')

    def test_full_roundtrip(self):
        self.save()
        latent, frames, boxes, count, padded, fps = hst.HSTLoadTemplate().load("test")
        self.assertTrue(torch.equal(frames, self.frames))
        self.assertEqual(boxes, self.boxes)
        self.assertEqual((count, padded, fps), (4, 5, 30))
        self.assertEqual(latent["extra"], self.latent["extra"])
        for field in ("samples", "noise_mask"):
            for before, after in zip(self.latent[field].unbind(), latent[field].unbind()):
                self.assertEqual(before.dtype, after.dtype)
                self.assertEqual(before.shape, after.shape)
                self.assertTrue(torch.equal(before, after))
        meta = json.loads((hst.template_dir("test") / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(meta["roundtrip_equal"])
        self.assertEqual(meta["recipe"], {"order": "reverse"})

    def test_existing_template_is_not_overwritten(self):
        self.save()
        manifest = hst.template_dir("test") / "manifest.json"
        before = manifest.read_bytes()
        with self.assertRaises(FileExistsError):
            self.save()
        self.assertEqual(before, manifest.read_bytes())

    def test_bbox_corruption_is_rejected(self):
        self.save()
        (hst.template_dir("test") / "bboxes.json").write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            hst.HSTLoadTemplate().load("test")

    def test_tensor_corruption_is_rejected(self):
        self.save()
        with (hst.template_dir("test") / "tensors.safetensors").open("ab") as handle:
            handle.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            hst.HSTLoadTemplate().load("test")

    def test_path_traversal_is_rejected(self):
        for value in ("../escape", "a/b", "a\\b", "", "a" * 97, ".", "..", "a.", "a ", "CON", "NUL.txt", "a:b"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                hst.template_dir(value)

    def test_dotted_and_chinese_names_roundtrip(self):
        for name in ("male.saishi.6888.shot1", "男角色 模板.v1"):
            with self.subTest(name=name):
                hst.HSTSaveTemplate().save(name, self.latent, self.frames, self.boxes, 4, 30, "{}")
                result = hst.HSTLoadTemplate().load(name)
                self.assertTrue(torch.equal(result[1], self.frames))
                self.assertEqual(result[2], self.boxes)

    def test_misaligned_bbox_is_rejected_before_write(self):
        with self.assertRaisesRegex(ValueError, "frame counts differ"):
            hst.HSTSaveTemplate().save("test", self.latent, self.frames, self.boxes[:2], 4, 30, "{}")
        self.assertFalse(hst.template_dir("test").exists())


if __name__ == "__main__":
    unittest.main()
