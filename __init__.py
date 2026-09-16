import hashlib
import json
import re
from pathlib import Path, PureWindowsPath

import torch
from safetensors.torch import save_file, load_file
import folder_paths
from comfy.nested_tensor import NestedTensor


def template_dir(name):
    path = Path(name)
    if path.is_absolute():
        return path.resolve()
    if (not re.fullmatch(r"[\w .-]{1,96}", name)
            or name in (".", "..") or name.endswith((".", " "))
            or PureWindowsPath(name).is_reserved()):
        raise ValueError("Use an absolute template folder path or a 1-96 character template name; no relative paths, trailing dot/space or reserved names")
    root = (Path(folder_paths.get_input_directory()) / "headswap_templates").resolve()
    path = (root / name).resolve()
    if path.parent != root:
        raise ValueError("Template path is outside headswap_templates")
    return path


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pack(value, tensors):
    if isinstance(value, NestedTensor):
        return {"kind": "nested", "items": [pack(v, tensors) for v in value.unbind()]}
    if isinstance(value, torch.Tensor):
        key = "tensor_" + str(len(tensors))
        tensors[key] = value.detach().cpu().contiguous().clone()
        return {"kind": "tensor", "key": key}
    if isinstance(value, dict):
        return {"kind": "dict", "items": {k: pack(v, tensors) for k, v in value.items()}}
    if isinstance(value, (list, tuple)):
        return {"kind": "tuple" if isinstance(value, tuple) else "list", "items": [pack(v, tensors) for v in value]}
    if value is None or isinstance(value, (str, bool, int, float)):
        return {"kind": "scalar", "value": value}
    raise TypeError("Unsupported template data: " + type(value).__name__)


def unpack(spec, tensors):
    kind = spec["kind"]
    if kind == "tensor":
        return tensors[spec["key"]]
    if kind == "nested":
        return NestedTensor([unpack(v, tensors) for v in spec["items"]])
    if kind == "dict":
        return {k: unpack(v, tensors) for k, v in spec["items"].items()}
    if kind in ("tuple", "list"):
        items = [unpack(v, tensors) for v in spec["items"]]
        return tuple(items) if kind == "tuple" else items
    if kind == "scalar":
        return spec["value"]
    raise ValueError("Unknown template field kind: " + kind)


class HSTSaveTemplate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "template_name": ("STRING", {"default": "female_reverse_v1", "tooltip": "模板名称（默认 input/headswap_templates 下）或模板文件夹的绝对路径。保存时目标文件夹必须不存在。"}),
            "av_latent": ("LATENT",),
            "original_images": ("IMAGE",),
            "bboxes": ("BOUNDING_BOX", {"forceInput": True}),
            "frame_count": ("INT", {"default": 129, "min": 1}),
            "fps": ("FLOAT", {"default": 30.0, "min": 0.01}),
            "recipe_json": ("STRING", {"default": "{}", "multiline": True}),
        }}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("template_name",)
    FUNCTION = "save"
    CATEGORY = "HeadSwap/Template"
    OUTPUT_NODE = True

    def save(self, template_name, av_latent, original_images, bboxes, frame_count, fps, recipe_json):
        path = template_dir(template_name)
        if path.exists():
            raise FileExistsError("Template already exists. Use a new version name: " + template_name)
        if not 0 < frame_count <= len(original_images):
            raise ValueError("Output frame count exceeds cached background frames")
        if isinstance(bboxes, list) and len(bboxes) != len(original_images):
            raise ValueError("Bbox and background frame counts differ")
        recipe = json.loads(recipe_json)
        tensors = {}
        spec = pack({"av_latent": av_latent, "original_images": original_images}, tensors)
        path.mkdir(parents=True)
        tensor_path = path / "tensors.safetensors"
        save_file(tensors, str(tensor_path))
        restored = load_file(str(tensor_path), device="cpu")
        for key, tensor in tensors.items():
            actual = restored[key]
            if tensor.dtype != actual.dtype or tensor.shape != actual.shape or not torch.equal(tensor, actual):
                raise ValueError("Template roundtrip differs: " + key)
        bbox_text = json.dumps(bboxes, ensure_ascii=False, allow_nan=False)
        (path / "bboxes.json").write_text(bbox_text, encoding="utf-8")
        manifest = {
            "schema": 1, "template_name": template_name, "frame_count": frame_count,
            "h3_frames": len(original_images), "fps": fps, "data": spec,
            "tensor_sha256": digest(tensor_path), "bbox_sha256": digest(path / "bboxes.json"),
            "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in tensors.items()},
            "roundtrip_equal": True, "recipe": recipe,
        }
        temp = path / "manifest.pending"
        temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path / "manifest.json")
        print("HeadSwap template saved and verified: " + str(path))
        return {"ui": {"text": [str(path), "Tensor roundtrip: exact"]}, "result": (template_name,)}


class HSTLoadTemplate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"template_name": ("STRING", {"default": "female_reverse_v1", "tooltip": "模板名称或模板文件夹的绝对路径；文件夹内需包含 manifest.json、tensors.safetensors 和 bboxes.json。"})}}
    RETURN_TYPES = ("LATENT", "IMAGE", "BOUNDING_BOX", "INT", "INT", "FLOAT")
    RETURN_NAMES = ("av_latent", "original_images", "bboxes", "frame_count", "h3_frames", "fps")
    FUNCTION = "load"
    CATEGORY = "HeadSwap/Template"

    @classmethod
    def IS_CHANGED(cls, template_name):
        path = template_dir(template_name)
        return tuple((path / n).stat().st_mtime_ns for n in ("manifest.json", "tensors.safetensors", "bboxes.json"))

    def load(self, template_name):
        path = template_dir(template_name)
        meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if meta["schema"] != 1:
            raise ValueError("Unsupported template schema")
        for filename, key in (("tensors.safetensors", "tensor_sha256"), ("bboxes.json", "bbox_sha256")):
            if digest(path / filename) != meta[key]:
                raise ValueError("Template checksum mismatch: " + filename)
        tensors = load_file(str(path / "tensors.safetensors"), device="cpu")
        data = unpack(meta["data"], tensors)
        bboxes = json.loads((path / "bboxes.json").read_text(encoding="utf-8"))
        return (data["av_latent"], data["original_images"], bboxes, meta["frame_count"], meta["h3_frames"], meta["fps"])


NODE_CLASS_MAPPINGS = {"HSTSaveTemplate": HSTSaveTemplate, "HSTLoadTemplate": HSTLoadTemplate}
NODE_DISPLAY_NAME_MAPPINGS = {"HSTSaveTemplate": "HeadSwap 保存预制模板", "HSTLoadTemplate": "HeadSwap 加载预制模板"}
