# ComfyUI-HeadSwapTemplate

把固定视频换头流程的中间结果预制成模板，后续更换角色图时复用视频 latent、noise mask、逐帧 bbox 和回贴背景。

Provides two ComfyUI nodes to save and load reusable head-swap templates, preserving joint audio/video latents, noise masks, background frames and bounding boxes.

## 安装

在 ComfyUI 的 `custom_nodes` 目录运行：

```bash
git clone https://github.com/lingziwyh/ComfyUI-HeadSwapTemplate.git
```

使用已安装的节点热重载工具加载后刷新前端，或重启 ComfyUI。

依赖现有 ComfyUI 环境中的 PyTorch、safetensors 和 `comfy.nested_tensor.NestedTensor`，Python 3.11+。本节点包不包含模型。若使用下面的换头流程，还需安装 MaskVidExperiments 及原工作流的模型和节点。

## 两个节点

### HeadSwap 保存预制模板 / HSTSaveTemplate

| 输入 | 连接内容 |
| --- | --- |
| `template_name` | 模板名称或模板文件夹的绝对路径。名称支持中文、字母、数字、点号、内部空格、下划线和连字符，最长 96 字符，不能以点或空格结尾或使用系统保留名；不接受相对路径 |
| `av_latent` | 采样器前的完整 LATENT，包含 samples、noise_mask 及额外字段；支持 ComfyUI 音视频 NestedTensor |
| `original_images` | 与 latent/bbox 对齐的回贴背景帧，包含已有的倒序、尺寸处理和末帧补齐 |
| `bboxes` | Subject Crop 的 bbox 输出，单个框字典或逐帧框列表 |
| `frame_count` | 最终需要保留的帧数，不含末帧补齐 |
| `fps` | 输出帧率 |
| `recipe_json` | 可选说明和配方的 JSON 文本，默认填 `{}`；内容会明文保存 |

填写名称时，将模板保存到 `ComfyUI/input/headswap_templates/<template_name>/`；填写绝对路径时，直接保存到指定文件夹，自动创建缺失的父目录。目标目录已存在时拒绝覆盖；修改模板时使用新名称或新路径。未完成的导出目录也会保留，重试请使用新名称。

例如两个节点的 `template_name` 都可以填 `秋日女模板.v1`，或 `C:\Users\Admin\Desktop\秋日女模板.v1`（也支持 Windows 正斜杠路径）。直接填文件夹路径，不加引号，不填 `manifest.json` 文件路径。绝对路径指向运行 ComfyUI 的机器。

### HeadSwap 加载预制模板 / HSTLoadTemplate

填写同一模板名称或绝对路径。新旧模板均可整目录移动，加载时填写新路径即可。输出依次为：

1. `av_latent` → 采样器的 latent 输入。
2. `original_images` → Subject Uncrop 的背景输入。
3. `bboxes` → Subject Uncrop 的 bbox 输入。
4. `frame_count` → 最终截取帧数。
5. `h3_frames` → H3 条件节点的长度，包含末帧补齐。
6. `fps` → 视频输出帧率。

角色图及其 H3/Qwen 条件编码仍然需要每张执行。模型采样、生成结果的 VAE 解码、回贴和超分也继续在线执行。

## 接线

```text
预制一次：
视频 + mask → 对齐/倒序/补帧 → MaskCleanup → SubjectCrop
                                               ├─ 视频 VAE + latent mask ─┐
静音 → 音频 VAE + 零 noise mask ───────────────────────────────────────────┤
                                                        AV 合并 → 保存模板
对齐后的背景 + SubjectCrop bbox + 帧数/FPS ────────────────────────────────┘

重复推理：
角色图 → H3 条件编码 ────────────────┐
加载模板.av_latent ───────────────→ Sampling → Decode → SubjectUncrop → 输出
加载模板.original_images / bboxes ──────────────────────┘
```

如果原工作流先倒序推理再恢复正序，缓存内的视频、latent、mask、bbox 必须保持同一推理顺序，先回贴再按原流程恢复正序。

## 数据格式与验证

- 新模板（schema 2）将原始 MP4 逐字节复制为 `source.mp4`。文件包含**完整视频和原有音轨**，即使工作流只取其中几帧。移动模板时需复制整个目录。加载时无需原输入目录。
- 保存节点沿 `original_images` 的连线自动查找输入目录中的 `VHS_LoadVideo`，无需修改工作流。可复现跳帧、抽帧、截取帧数、倒序、nearest-exact 缩放和重复末帧。通过 OpenCV 的 FFmpeg 后端解码，保存前逐帧与输入背景比对，加载时校验视频和解码结果。若加载时不一致，请检查 OpenCV 版本和模板完整性。
- 旧模板（schema 1）继续直接读取完整背景张量。保存时找不到适用的 MP4、缺少 OpenCV 或无法精确复现画面时，自动保存为此格式。查看节点执行结果中的 `MP4 + Latent` 或 `Full frames + Latent (legacy)` 区分两种格式。旧版插件无法加载 schema 2。
- `tensors.safetensors`：按原 dtype 保存 tensor，不额外量化；保存后逐项读取并检查 shape、dtype 和数值完全一致。
- `bboxes.json`：完整 bbox 结构。
- `manifest.json`：schema 版本、数据结构、帧数、帧率、配方和数据文件 SHA-256。最后写入，作为导出完成标记。
- 加载时验证 SHA-256，并重建音视频 NestedTensor 和 noise_mask。
- 普通 Save Latent 不能代替本节点：仅保存 samples 会遗漏换头区域的 noise_mask。

文件校验用于发现损坏，不是数字签名。模板包含原始背景和可能的配方信息，分享时应按素材本身的权限处理。

## 使用范围

已在 ComfyUI 0.35.1、Python 3.11.9、PyTorch 2.9.1+cu130、MiniMax H3 + MaskVidExperiments 的本地工作流验证：预制数据原值往返一致，缓存链成功生成 129 帧、30 fps 的无音频视频。

MP4 模板节省磁盘空间，加载时仍需解码、校验并在内存中还原完整背景。复用依靠 ComfyUI 自身的节点缓存，其生存期由 ComfyUI 管理。

固定视频/mask、截取与倒序规则、尺寸、裁剪或 mask 参数、视频/音频 VAE 改变后应重新预制。移动机器时复制整个模板目录，并保持匹配的运行环境。缓存不包含模型权重。

## 测试

在 ComfyUI 根目录，用该环境的 Python 运行：

```bash
python custom_nodes/ComfyUI-HeadSwapTemplate/tests/test_roundtrip.py
```

MIT License.
