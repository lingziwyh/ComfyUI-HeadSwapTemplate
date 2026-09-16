import hashlib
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

    def test_digest_without_file_digest(self):
        path = Path(self.temp.name) / "data.bin"
        with patch.dict(hashlib.__dict__):
            hashlib.__dict__.pop("file_digest", None)
            for data in (b"", b"abc", bytes(range(256)) * 8192 + b"tail"):
                with self.subTest(size=len(data)):
                    path.write_bytes(data)
                    self.assertEqual(hst.digest(path), hashlib.sha256(data).hexdigest())

    def test_roundtrip_without_file_digest(self):
        with patch.dict(hashlib.__dict__):
            hashlib.__dict__.pop("file_digest", None)
            self.save()
            loaded = hst.HSTLoadTemplate().load("test")
        self.assertTrue(torch.equal(loaded[1], self.frames))
        self.assertEqual(loaded[2:], (self.boxes, 4, 5, 30))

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

    def test_absolute_path_roundtrip_and_no_overwrite(self):
        target = Path(self.temp.name) / "Desktop" / "中文 模板.v1"
        name = str(target)
        saved = hst.HSTSaveTemplate().save(name, self.latent, self.frames, self.boxes, 4, 30, "{}")
        self.assertEqual(saved["result"], (name,))
        self.assertEqual(hst.template_dir(name), target.resolve())
        loaded = hst.HSTLoadTemplate().load(name)
        self.assertTrue(torch.equal(loaded[1], self.frames))
        self.assertEqual(loaded[2:], (self.boxes, 4, 5, 30))
        for field in ("samples", "noise_mask"):
            for before, after in zip(self.latent[field].unbind(), loaded[0][field].unbind()):
                self.assertTrue(torch.equal(before, after))
        before = (target / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            hst.HSTSaveTemplate().save(name, self.latent, self.frames, self.boxes, 4, 30, "{}")
        self.assertEqual(before, (target / "manifest.json").read_bytes())
        self.assertEqual(len(hst.HSTLoadTemplate.IS_CHANGED(name)), 3)

    def test_named_template_can_be_moved_and_loaded_by_absolute_path(self):
        self.save()
        target = Path(self.temp.name) / "已移动模板"
        hst.template_dir("test").rename(target)
        loaded = hst.HSTLoadTemplate().load(target.as_posix())
        self.assertTrue(torch.equal(loaded[1], self.frames))
        self.assertEqual(loaded[2], self.boxes)
        (target / "bboxes.json").write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            hst.HSTLoadTemplate().load(str(target))


if __name__ == "__main__":
    unittest.main()
