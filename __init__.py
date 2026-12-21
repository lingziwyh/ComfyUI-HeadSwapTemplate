import hashlib
import json
import logging
import re
import shutil
from pathlib import Path, PureWindowsPath

try:
    import cv2
except ImportError:
    cv2 = None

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
    with open(path, "rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        checksum = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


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


def background_source(prompt, unique_id):
    # Follow only the background branch. Other video loaders may contain masks.
    link = prompt.get(str(unique_id), {}).get("inputs", {}).get("original_images")
    upstream = {"GetImageRangeFromBatch": "images", "ImageBatch": "image1",
                "ImageResizeKJv2": "image", "ReverseImageBatch": "images"}
    reverse = False
    seen = set()
    while isinstance(link, list) and len(link) == 2 and link[1] == 0:
        key = str(link[0])
        if key in seen:
            return None
        seen.add(key)
        node = prompt.get(key, {})
        kind = node.get("class_type")
        inputs = node.get("inputs", {})
        if kind == "VHS_LoadVideo":
            video = inputs.get("video")
            if not isinstance(video, str) or not video.lower().endswith(".mp4"):
                return None
            source = Path(folder_paths.get_annotated_filepath(video)).resolve()
            if not source.is_relative_to(Path(folder_paths.get_input_directory()).resolve()) or not source.is_file():
                return None
            skip = inputs.get("skip_first_frames", 0)
            step = inputs.get("select_every_nth", 1)
            if not isinstance(skip, int) or not isinstance(step, int) or skip < 0 or step < 1:
                return None
            return source, {"skip": skip, "step": step, "reverse": reverse}
        if kind not in upstream:
            return None
        if kind == "ReverseImageBatch":
            reverse = not reverse
        link = inputs.get(upstream[kind])
    return None


def replay_background(video, settings, count, padded, reference=None):
    if cv2 is None:
        raise RuntimeError("OpenCV is required to read MP4 templates")
    h, w = settings["height"], settings["width"]
    skip, step = settings["skip"], settings["step"]
    if not (0 < count <= padded and h > 0 and w > 0 and skip >= 0 and step >= 1):
        raise ValueError("Invalid MP4 template dimensions or frame range")
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot decode source.mp4")
        frames = None
        # Bind the hash to the output order and padding as well as the decoded pixels.
        layout = [count, padded, h, w, skip, step, settings["reverse"]]
        checksum = hashlib.sha256(json.dumps(layout).encode("ascii"))
        for i in range(count):
            for _ in range(skip if i == 0 else step - 1):
                if not cap.grab():
                    raise ValueError("MP4 ends before the requested frame")
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode MP4 frame {i}")
            rgb = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).float().div_(255)
            if rgb.shape[:2] != (h, w):
                rgb = torch.nn.functional.interpolate(
                    rgb.movedim(-1, 0).unsqueeze(0), size=(h, w), mode="nearest-exact"
                )[0].movedim(0, -1).contiguous()
            index = count - 1 - i if settings["reverse"] else i
            if reference is None:
                if frames is None:
                    frames = torch.empty((padded, h, w, 3), dtype=torch.float32, device="cpu")
                frames[index].copy_(rgb)
            elif not torch.equal(rgb, reference[index].cpu()):
                raise ValueError(f"Background differs at frame {index}")
            if index == count - 1:
                last = rgb
            checksum.update(rgb.numpy())
    finally:
        cap.release()
    if padded > count:
        if reference is None:
            frames[count:].copy_(last)
        elif not torch.equal(reference[count:].cpu(), last.expand(padded - count, -1, -1, -1)):
            raise ValueError("Background padding differs")
    return frames, checksum.hexdigest()


def save_background(path, prompt, unique_id, images, count):
    if cv2 is None or images.dtype != torch.float32 or images.ndim != 4 or images.shape[-1] != 3:
        return None
    source = background_source(prompt, unique_id)
    if source is None:
        return None
    video, settings = source
    settings.update(height=images.shape[1], width=images.shape[2], resize="nearest-exact")
    target = path / "source.mp4"
    shutil.copyfile(video, target)
    try:
        _, checksum = replay_background(target, settings, count, len(images), reference=images)
    except (ValueError, cv2.error) as exc:
        target.unlink()
        logging.warning("HeadSwap falling back to full frames: %s", exc)
        return None
    settings.update(sha256=digest(target), rgb_sha256=checksum)
    return settings


class HSTSaveTemplate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "template_name": ("STRING", {"default": "female_reverse_v1", "tooltip": "填新名称或新文件夹绝对路径。优先打包整个原始 MP4（含原音轨），无法精确还原时保存完整帧。"}),
            "av_latent": ("LATENT",),
            "original_images": ("IMAGE",),
            "bboxes": ("BOUNDING_BOX", {"forceInput": True}),
            "frame_count": ("INT", {"default": 129, "min": 1}),
            "fps": ("FLOAT", {"default": 30.0, "min": 0.01}),
            "recipe_json": ("STRING", {"default": "{}", "multiline": True}),
        }, "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("template_name",)
    FUNCTION = "save"
    CATEGORY = "HeadSwap/Template"
    OUTPUT_NODE = True

    def save(self, template_name, av_latent, original_images, bboxes, frame_count, fps, recipe_json,
             prompt=None, unique_id=None):
        path = template_dir(template_name)
        if path.exists():
            raise FileExistsError("Template already exists. Use a new version name: " + template_name)
        if not 0 < frame_count <= len(original_images):
            raise ValueError("Output frame count exceeds cached background frames")
        if isinstance(bboxes, list) and len(bboxes) != len(original_images):
            raise ValueError("Bbox and background frame counts differ")
        recipe = json.loads(recipe_json)
        path.mkdir(parents=True)
        background = save_background(path, prompt or {}, unique_id, original_images, frame_count)
        data = {"av_latent": av_latent}
        if background is None:
            data["original_images"] = original_images
        tensors = {}
        spec = pack(data, tensors)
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
            "schema": 2 if background else 1, "template_name": template_name, "frame_count": frame_count,
            "h3_frames": len(original_images), "fps": fps, "data": spec,
            "tensor_sha256": digest(tensor_path), "bbox_sha256": digest(path / "bboxes.json"),
            "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in tensors.items()},
            "roundtrip_equal": True, "recipe": recipe,
        }
        if background:
            manifest["background"] = background
        temp = path / "manifest.pending"
        temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path / "manifest.json")
        mode = "MP4 + Latent" if background else "Full frames + Latent (legacy)"
        print(f"HeadSwap template saved and verified ({mode}): {path}")
        return {"ui": {"text": [str(path), "Tensor roundtrip: exact", mode]}, "result": (template_name,)}


class HSTLoadTemplate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"template_name": ("STRING", {"default": "female_reverse_v1", "tooltip": "模板名称或文件夹绝对路径。兼容旧模板，MP4 模板需保留同目录的 source.mp4。"})}}
    RETURN_TYPES = ("LATENT", "IMAGE", "BOUNDING_BOX", "INT", "INT", "FLOAT")
    RETURN_NAMES = ("av_latent", "original_images", "bboxes", "frame_count", "h3_frames", "fps")
    FUNCTION = "load"
    CATEGORY = "HeadSwap/Template"

    @classmethod
    def IS_CHANGED(cls, template_name):
        path = template_dir(template_name)
        files = ["manifest.json", "tensors.safetensors", "bboxes.json"]
        if (path / "source.mp4").is_file():
            files.append("source.mp4")
        return tuple((path / n).stat().st_mtime_ns for n in files)

    def load(self, template_name):
        path = template_dir(template_name)
        meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if meta["schema"] not in (1, 2):
            raise ValueError("Unsupported template schema")
        for filename, key in (("tensors.safetensors", "tensor_sha256"), ("bboxes.json", "bbox_sha256")):
            if digest(path / filename) != meta[key]:
                raise ValueError("Template checksum mismatch: " + filename)
        tensors = load_file(str(path / "tensors.safetensors"), device="cpu")
        data = unpack(meta["data"], tensors)
        bboxes = json.loads((path / "bboxes.json").read_text(encoding="utf-8"))
        if meta["schema"] == 2:
            video = path / "source.mp4"
            settings = meta["background"]
            if settings["resize"] != "nearest-exact":
                raise ValueError("Unsupported MP4 template resize method")
            if digest(video) != settings["sha256"]:
                raise ValueError("Template checksum mismatch: source.mp4")
            frames, checksum = replay_background(video, settings, meta["frame_count"], meta["h3_frames"])
            if checksum != settings["rgb_sha256"]:
                raise ValueError("MP4 decoded frames differ. Check the OpenCV version or rebuild the template.")
            data["original_images"] = frames
        return (data["av_latent"], data["original_images"], bboxes, meta["frame_count"], meta["h3_frames"], meta["fps"])


NODE_CLASS_MAPPINGS = {"HSTSaveTemplate": HSTSaveTemplate, "HSTLoadTemplate": HSTLoadTemplate}
NODE_DISPLAY_NAME_MAPPINGS = {"HSTSaveTemplate": "HeadSwap 保存预制模板", "HSTLoadTemplate": "HeadSwap 加载预制模板"}
