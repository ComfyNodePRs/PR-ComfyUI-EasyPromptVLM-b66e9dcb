import os
import io
import gc
import re
import base64
import struct
import inspect

import numpy as np
from PIL import Image

import folder_paths
import comfy.model_management as mm

from llama_cpp import Llama

# ---------------------------------------------------------------------------
# Handler imports (JamePeng's llama-cpp-python fork).
# Everything is optional: whatever is missing in the installed wheel simply
# won't be available for autodetection, and we fall back to the generic
# template-driven handler.
# ---------------------------------------------------------------------------
def _try_import(name):
    try:
        from llama_cpp import llama_multimodal as _mm_mod
        return getattr(_mm_mod, name, None)
    except Exception:
        pass
    try:
        from llama_cpp import llama_chat_format as _fmt_mod
        return getattr(_fmt_mod, name, None)
    except Exception:
        return None

GenericMTMDChatHandler   = _try_import("GenericMTMDChatHandler")
Qwen3VLChatHandler       = _try_import("Qwen3VLChatHandler")
Qwen25VLChatHandler      = _try_import("Qwen25VLChatHandler")
Qwen35ChatHandler        = _try_import("Qwen35ChatHandler")
Gemma3ChatHandler        = _try_import("Gemma3ChatHandler")
Gemma4ChatHandler        = _try_import("Gemma4ChatHandler")
MiniCPMv26ChatHandler    = _try_import("MiniCPMv26ChatHandler")
MiniCPMv45ChatHandler    = _try_import("MiniCPMv45ChatHandler")
MiniCPMV46ChatHandler    = _try_import("MiniCPMV46ChatHandler") or _try_import("MiniCPMv46ChatHandler")
GLM46VChatHandler        = _try_import("GLM46VChatHandler")
GLM41VChatHandler        = _try_import("GLM41VChatHandler")
LFM2VLChatHandler        = _try_import("LFM2VLChatHandler")
LFM25VLChatHandler       = _try_import("LFM25VLChatHandler")
Llava15ChatHandler       = _try_import("Llava15ChatHandler")
Llava16ChatHandler       = _try_import("Llava16ChatHandler")
MoondreamChatHandler     = _try_import("MoondreamChatHandler")
NanoLlavaChatHandler     = _try_import("NanoLlavaChatHandler")
Step3VLChatHandler       = _try_import("Step3VLChatHandler")
PaddleOCRChatHandler     = _try_import("PaddleOCRChatHandler")
GraniteDoclingChatHandler = _try_import("GraniteDoclingChatHandler")

LOG = "[EasyPromptVLM]"

# ---------------------------------------------------------------------------
# Model folder: ComfyUI/models/EasyPromptVLM (subfolders allowed)
# ---------------------------------------------------------------------------
_MODELS_DIR = os.path.join(folder_paths.models_dir, "EasyPromptVLM")
os.makedirs(_MODELS_DIR, exist_ok=True)

if "EasyPromptVLM" in folder_paths.folder_names_and_paths:
    _paths, _exts = folder_paths.folder_names_and_paths["EasyPromptVLM"]
    if _MODELS_DIR not in _paths:
        _paths.append(_MODELS_DIR)
    if isinstance(_exts, set):
        _exts.add(".gguf")
else:
    folder_paths.folder_names_and_paths["EasyPromptVLM"] = ([_MODELS_DIR], {".gguf"})


# ---------------------------------------------------------------------------
# Minimal GGUF metadata reader.
# Reads only the KV header (no tensors) to extract:
#   general.architecture, general.name, <arch>.block_count
# Long arrays (tokenizer vocab etc.) are skipped byte-wise, so this is fast.
# ---------------------------------------------------------------------------
_GGUF_SCALAR = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}

def _gguf_read_string(f):
    (ln,) = struct.unpack("<Q", f.read(8))
    return f.read(ln).decode("utf-8", errors="replace")

def _gguf_skip_or_read(f, vtype, want_value):
    if vtype == 8:  # string
        if want_value:
            return _gguf_read_string(f)
        (ln,) = struct.unpack("<Q", f.read(8))
        f.seek(ln, 1)
        return None
    if vtype == 9:  # array
        (atype,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        if atype == 8:
            for _ in range(count):
                (ln,) = struct.unpack("<Q", f.read(8))
                f.seek(ln, 1)
        elif atype in _GGUF_SCALAR:
            f.seek(_GGUF_SCALAR[atype][1] * count, 1)
        else:
            raise ValueError(f"Unknown GGUF array item type {atype}")
        return None
    if vtype in _GGUF_SCALAR:
        fmt, size = _GGUF_SCALAR[vtype]
        data = f.read(size)
        return struct.unpack(fmt, data)[0] if want_value else None
    raise ValueError(f"Unknown GGUF value type {vtype}")

def read_gguf_meta(path):
    """Returns {'architecture': str|None, 'name': str|None, 'block_count': int|None}"""
    meta = {"architecture": None, "name": None, "block_count": None}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return meta
            f.read(4)                                   # version
            f.read(8)                                   # tensor count
            (kv_count,) = struct.unpack("<Q", f.read(8))
            wanted_static = {"general.architecture", "general.name"}
            for _ in range(kv_count):
                key = _gguf_read_string(f)
                (vtype,) = struct.unpack("<I", f.read(4))
                want = key in wanted_static or key.endswith(".block_count")
                val = _gguf_skip_or_read(f, vtype, want)
                if key == "general.architecture":
                    meta["architecture"] = str(val)
                elif key == "general.name":
                    meta["name"] = str(val)
                elif key.endswith(".block_count") and meta["block_count"] is None:
                    try:
                        meta["block_count"] = int(val)
                    except (TypeError, ValueError):
                        pass
                if meta["architecture"] and meta["name"] and meta["block_count"]:
                    break
    except Exception as e:
        print(f"{LOG} Failed to read GGUF metadata from {path}: {e}")
    return meta


# ---------------------------------------------------------------------------
# Chat handler autodetection.
# Match order matters: more specific substrings first.
# Each entry: (list of substrings, handler class, human-readable label)
# Substrings are tested against "<gguf architecture>|<gguf name>|<file path>",
# all lowercased.
# ---------------------------------------------------------------------------
_HANDLER_RULES = [
    (["qwen3vl", "qwen3-vl", "qwen3_vl"],                    Qwen3VLChatHandler,    "Qwen3-VL"),
    (["qwen3.5", "qwen35", "qwen3_5", "qwen3.6", "qwen36"],  Qwen35ChatHandler,     "Qwen3.5/3.6"),
    (["qwen2.5-vl", "qwen25vl", "qwen2.5vl", "qwen2vl", "qwen2-vl", "mineru"],
                                                             Qwen25VLChatHandler,   "Qwen2.5-VL"),
    (["gemma-4", "gemma4", "gemma 4"],                       Gemma4ChatHandler,     "Gemma4"),
    (["gemma-3", "gemma3", "gemma 3"],                       Gemma3ChatHandler,     "Gemma3"),
    (["minicpm-v-4_6", "minicpm-v4.6", "minicpmv4.6", "minicpm-v-4.6"],
                                                             MiniCPMV46ChatHandler, "MiniCPM-v4.6"),
    (["minicpm-v-4_5", "minicpm-v4.5", "minicpmv4.5", "minicpm-v-4.5"],
                                                             MiniCPMv45ChatHandler, "MiniCPM-v4.5"),
    (["minicpm"],                                            MiniCPMv26ChatHandler, "MiniCPM-v2.6"),
    (["glm-4.6", "glm4.6", "glm46"],                         GLM46VChatHandler,     "GLM-4.6V"),
    (["glm-4.1", "glm4.1", "glm41", "glm4v", "glm-4v"],      GLM41VChatHandler,     "GLM-4.1V"),
    (["lfm2.5", "lfm25"],                                    LFM25VLChatHandler,    "LFM2.5-VL"),
    (["lfm2", "lfm-2"],                                      LFM2VLChatHandler,     "LFM2-VL"),
    (["llava-v1.6", "llava-1.6", "llava1.6", "llava16"],     Llava16ChatHandler,    "LLaVA-1.6"),
    (["llava"],                                              Llava15ChatHandler,    "LLaVA-1.5"),
    (["moondream"],                                          MoondreamChatHandler,  "Moondream2"),
    (["nanollava"],                                          NanoLlavaChatHandler,  "nanoLLaVA"),
    (["step3", "step-3"],                                    Step3VLChatHandler,    "Step3-VL"),
    (["paddleocr"],                                          PaddleOCRChatHandler,  "PaddleOCR-VL"),
    (["granite", "docling"],                                 GraniteDoclingChatHandler, "Granite-Docling"),
]

def detect_handler(model_path, meta):
    haystack = "|".join(filter(None, [
        (meta.get("architecture") or ""),
        (meta.get("name") or ""),
        model_path,
    ])).lower()

    for substrings, cls, label in _HANDLER_RULES:
        if cls is None:
            continue
        if any(s in haystack for s in substrings):
            return cls, label

    if GenericMTMDChatHandler is not None:
        return GenericMTMDChatHandler, "Generic (model's own chat template)"

    raise RuntimeError(
        f"{LOG} Could not autodetect a chat handler for '{os.path.basename(model_path)}' "
        "and GenericMTMDChatHandler is unavailable. Please update llama-cpp-python "
        "from https://github.com/JamePeng/llama-cpp-python/releases"
    )


def build_handler(handler_cls, label, mmproj_path, image_min_tokens, thinking):
    """Instantiate a handler, tolerating both new (mmproj_path) and old
    (clip_model_path) constructor signatures, and both attribute names.

    `thinking` (bool) is routed to whichever reasoning switch the handler
    exposes: `force_reasoning` (Qwen3-VL) or `enable_thinking`
    (Qwen3.5/3.6, MiniCPM-v4.5/4.6, GLM-4.6V, Gemma4, Step3-VL).
    Handlers without such a switch simply ignore the setting.
    """
    kwargs = {"verbose": False}
    if image_min_tokens > 0:
        kwargs["image_min_tokens"] = image_min_tokens
    if handler_cls is GenericMTMDChatHandler and GenericMTMDChatHandler is not None:
        kwargs["chat_format"] = None  # resolve from the model's own template

    try:
        params = inspect.signature(handler_cls.__init__).parameters
    except (TypeError, ValueError):
        params = {}
    if "force_reasoning" in params:
        kwargs["force_reasoning"] = thinking
    elif "enable_thinking" in params:
        kwargs["enable_thinking"] = thinking

    try:
        return handler_cls(mmproj_path=mmproj_path, **kwargs)
    except TypeError:
        # Older fork builds used clip_model_path and may not know newer kwargs
        kwargs.pop("image_min_tokens", None)
        kwargs.pop("chat_format", None)
        return handler_cls(clip_model_path=mmproj_path, **kwargs)


def handler_mmproj(handler):
    """Read the mmproj path back from a handler across fork versions."""
    if handler is None:
        return None
    return getattr(handler, "mmproj_path", None) or getattr(handler, "clip_model_path", None)


# ---------------------------------------------------------------------------
# Module-level cache: one loaded model at a time.
# ---------------------------------------------------------------------------
class _STATE:
    llm = None
    handler = None
    handler_label = None
    load_config = None

    @classmethod
    def unload(cls):
        try:
            if cls.llm is not None:
                cls.llm.close()
        except Exception:
            pass
        try:
            if cls.handler is not None and hasattr(cls.handler, "_exit_stack"):
                cls.handler._exit_stack.close()
        except Exception:
            pass
        cls.llm = None
        cls.handler = None
        cls.handler_label = None
        cls.load_config = None
        gc.collect()
        mm.soft_empty_cache()


# Let ComfyUI reclaim llama.cpp's VRAM: when ComfyUI decides to unload all of
# its models (e.g. under memory pressure), also drop our loaded llm.
if not hasattr(mm, "_easypromptvlm_unload_hook"):
    mm._easypromptvlm_unload_hook = mm.unload_all_models

    def _hooked_unload_all_models(*args, **kwargs):
        if _STATE.llm is not None:
            print(f"{LOG} ComfyUI requested VRAM, unloading llama.cpp...")
            _STATE.unload()
        return mm._easypromptvlm_unload_hook(*args, **kwargs)

    mm.unload_all_models = _hooked_unload_all_models


def resolve_mmproj(model_rel, mmproj_choice):
    """Resolve the mmproj selection ('auto'/'None'/explicit) to a full path or None."""
    if mmproj_choice == "None":
        return None
    if mmproj_choice != "auto":
        return folder_paths.get_full_path("EasyPromptVLM", mmproj_choice)

    # auto: look for a *mmproj*.gguf next to the model file
    model_full = folder_paths.get_full_path("EasyPromptVLM", model_rel)
    model_dir = os.path.dirname(model_full)
    candidates = sorted(
        f for f in os.listdir(model_dir)
        if f.lower().endswith(".gguf") and "mmproj" in f.lower()
    )
    if not candidates:
        return None
    if len(candidates) > 1:
        print(f"{LOG} Multiple mmproj files found next to the model, using '{candidates[0]}'. "
              f"Select one explicitly if that's wrong: {candidates}")
    return os.path.join(model_dir, candidates[0])


def tensor_batch_to_data_urls(images):
    """Comfy IMAGE tensor [B,H,W,C] float32 0..1 -> list of base64 JPEG data URLs."""
    urls = []
    arr = images.cpu().numpy()
    for frame in arr:
        img = Image.fromarray(np.clip(frame * 255.0, 0, 255).astype(np.uint8))
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        urls.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8"))
    return urls


def strip_reasoning(text):
    """Remove reasoning artifacts from model output:
    - <think>...</think> blocks (Qwen and most thinking models)
    - <|channel>name ... <channel|> blocks (Gemma 4 emits thoughts in a
      'thought' channel; strip any channel content and keep the final answer)
    - stray <|think|> markers
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Unclosed leading think block (model was cut off or template pre-opened it)
    if "</think>" in text:
        text = text.split("</think>")[-1]

    text = re.sub(r"<\|channel>.*?<channel\|>", "", text, flags=re.DOTALL)
    # Unclosed channel: keep only what follows the last channel close, or drop
    # a trailing opened channel entirely
    if "<channel|>" in text:
        text = text.split("<channel|>")[-1]
    if "<|channel>" in text:
        text = text.split("<|channel>")[0]

    text = text.replace("<|think|>", "")
    return text.strip()


# ---------------------------------------------------------------------------
# The node
# ---------------------------------------------------------------------------
class EasyPromptVLM:
    @classmethod
    def INPUT_TYPES(cls):
        all_files = folder_paths.get_filename_list("EasyPromptVLM")
        models = [f for f in all_files if "mmproj" not in f.lower()] or ["none found - put GGUF in models/EasyPromptVLM"]
        mmprojs = ["auto", "None"] + [f for f in all_files if "mmproj" in f.lower()]
        return {
            "required": {
                "model": (models, {"tooltip": "GGUF model from ComfyUI/models/EasyPromptVLM (subfolders supported)."}),
                "mmproj": (mmprojs, {"default": "auto", "tooltip": "auto = pick the mmproj GGUF lying next to the model file."}),
                "user_prompt": ("STRING", {"multiline": True, "default": "Describe this image in detail."}),
                "system_prompt": ("STRING", {"multiline": True, "default": ""}),
                "thinking": (["auto", "on", "off"], {"default": "auto",
                             "tooltip": "Chain-of-thought for models that support it (Qwen3-VL, Qwen3.5/3.6, "
                                        "MiniCPM-v4.5/4.6, GLM-4.6V, Gemma4, Step3-VL).\n"
                                        "auto = on if the model filename contains 'thinking'.\n"
                                        "<think> blocks are always stripped from the output."}),
                "n_ctx": ("INT", {"default": 8192, "min": 1024, "max": 262144, "step": 128}),
                "vram_limit": ("INT", {"default": -1, "min": -1, "max": 1024, "step": 1,
                                       "tooltip": "Approximate VRAM budget in GB. -1 = offload all layers to GPU."}),
                "image_min_tokens": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 32,
                                             "tooltip": "Minimum vision tokens per image (0 = model default).\n"
                                                        "Only meaningful for dynamic-resolution models (Qwen-VL family etc.);\n"
                                                        "fixed-resolution models (e.g. Gemma) reject it — the node then\n"
                                                        "automatically retries without it."}),
                "text_max_tokens": ("INT", {"default": 1024, "min": 1, "max": 8192, "step": 1}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "top_k": ("INT", {"default": 40, "min": 0, "max": 1000, "step": 1}),
                "temperature": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.01}),
                "repeat_penalty": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                                 "tooltip": "Sampling seed. 'control after generate' appears automatically on this widget."}),
                "unload_after_generation": ("BOOLEAN", {"default": True,
                                                        "tooltip": "Free llama.cpp (RAM/VRAM) as soon as the text is generated."}),
            },
            "optional": {
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "generate"
    CATEGORY = "EasyPromptVLM"

    def _ensure_loaded(self, model, mmproj, n_ctx, vram_limit, image_min_tokens, thinking):
        model_path = folder_paths.get_full_path("EasyPromptVLM", model)
        if model_path is None or not os.path.exists(model_path):
            raise FileNotFoundError(f"{LOG} Model file not found: {model}. "
                                    "Put your GGUF files into ComfyUI/models/EasyPromptVLM.")

        mmproj_path = resolve_mmproj(model, mmproj)

        if thinking == "auto":
            thinking_enabled = "thinking" in os.path.basename(model_path).lower()
        else:
            thinking_enabled = thinking == "on"

        load_config = {
            "model": model_path, "mmproj": mmproj_path, "n_ctx": n_ctx,
            "vram_limit": vram_limit, "image_min_tokens": image_min_tokens,
            "thinking": thinking_enabled,
        }
        if _STATE.llm is not None and _STATE.load_config == load_config:
            return

        _STATE.unload()

        meta = read_gguf_meta(model_path)
        handler = None
        handler_label = None
        if mmproj_path is not None:
            handler_cls, label = detect_handler(model_path, meta)
            handler_label = label
            print(f"{LOG} Autodetected chat handler: {label}"
                  f"{' (thinking mode)' if thinking_enabled else ''}"
                  f" | arch='{meta.get('architecture')}'")
            print(f"{LOG} Loading mmproj: {os.path.basename(mmproj_path)}")
            handler = build_handler(handler_cls, label, mmproj_path, image_min_tokens, thinking_enabled)

        # VRAM budget -> number of GPU layers
        n_gpu_layers = -1
        if vram_limit != -1:
            layers = meta.get("block_count") or 32
            model_gb = os.path.getsize(model_path) * 1.55 / (1024 ** 3)
            mmproj_gb = (os.path.getsize(mmproj_path) * 1.55 / (1024 ** 3)) if mmproj_path else 0.0
            layer_gb = model_gb / layers
            n_gpu_layers = max(1, int((vram_limit - mmproj_gb) / layer_gb))

        # Ask ComfyUI to free enough VRAM for the weights + mmproj + a margin
        # for the KV cache and compute buffers, before llama.cpp allocates.
        try:
            estimate = int(os.path.getsize(model_path) * 1.3)
            if mmproj_path:
                estimate += int(os.path.getsize(mmproj_path) * 1.3)
            estimate += 2 * (1024 ** 3)  # KV cache / compute buffer headroom
            mm.free_memory(estimate, mm.get_torch_device())
        except Exception:
            pass
        mm.soft_empty_cache()

        print(f"{LOG} Loading model: {os.path.basename(model_path)} "
              f"(n_ctx={n_ctx}, n_gpu_layers={n_gpu_layers})")
        try:
            llm = Llama(
                model_path,
                chat_handler=handler,
                n_gpu_layers=n_gpu_layers,
                n_ctx=n_ctx,
                verbose=False,
            )
        except RuntimeError:
            # verbose=False suppresses llama.cpp's own logs, so the real reason
            # (usually CUDA out-of-memory while allocating the context/KV cache)
            # is hidden. Free what we can and retry once with logs enabled so
            # the native error is visible in the console.
            print(f"{LOG} Context creation failed. Freeing VRAM and retrying "
                  f"with llama.cpp logs enabled to surface the real error...")
            gc.collect()
            try:
                mm.unload_all_models()
            except Exception:
                pass
            mm.soft_empty_cache()
            try:
                llm = Llama(
                    model_path,
                    chat_handler=handler,
                    n_gpu_layers=n_gpu_layers,
                    n_ctx=n_ctx,
                    verbose=True,
                )
            except RuntimeError as e:
                raise RuntimeError(
                    f"{LOG} llama.cpp could not create a context for "
                    f"'{os.path.basename(model_path)}'. The llama.cpp log above shows the "
                    f"exact reason; the most common one is insufficient VRAM for the model "
                    f"plus its KV cache. Try setting vram_limit a few GB below your GPU "
                    f"(offloads part of the layers to CPU), lowering n_ctx, or using a "
                    f"smaller quantization."
                ) from e

        # Eagerly initialize the mtmd (vision) context instead of letting it fail
        # lazily on the first generation. image_min_tokens is only supported by
        # dynamic-resolution models (Qwen-VL family etc.); fixed-resolution models
        # such as Gemma make mtmd_init_from_file fail with it set — in that case
        # rebuild the handler without the parameter and retry.
        if handler is not None and hasattr(handler, "_init_mtmd_context"):
            try:
                try:
                    handler._init_mtmd_context(llm)
                except Exception:
                    if image_min_tokens <= 0:
                        raise
                    print(f"{LOG} This model rejected image_min_tokens={image_min_tokens} "
                          f"(likely a fixed-resolution vision encoder). Retrying without it.")
                    try:
                        handler._exit_stack.close()
                    except Exception:
                        pass
                    handler = build_handler(handler_cls, label, mmproj_path, 0, thinking_enabled)
                    llm.chat_handler = handler
                    handler._init_mtmd_context(llm)
            except Exception:
                try:
                    llm.close()
                except Exception:
                    pass
                raise

        _STATE.llm = llm
        _STATE.handler = handler
        _STATE.handler_label = handler_label
        _STATE.load_config = load_config

    def generate(self, model, mmproj, user_prompt, system_prompt, thinking, n_ctx,
                 vram_limit, image_min_tokens, text_max_tokens, top_p, top_k,
                 temperature, repeat_penalty, seed, unload_after_generation, image=None):

        self._ensure_loaded(model, mmproj, n_ctx, vram_limit, image_min_tokens, thinking)

        if image is not None and handler_mmproj(_STATE.handler) is None:
            raise ValueError(f"{LOG} An image is connected, but no mmproj is loaded. "
                             "Set 'mmproj' to auto (with the mmproj GGUF placed next to the model) "
                             "or select it explicitly.")

        messages = []
        sys_text = system_prompt.strip()

        # Some models "think aloud" in plain prose and their template-level
        # thinking toggle does not work (notably Gemma4 E2B/E4B — the fork
        # documents enable_thinking as supported only on 31B and 26BA4B).
        # When thinking is off for such a model, suppress the reasoning via
        # an explicit instruction instead.
        cfg = _STATE.load_config or {}
        if not cfg.get("thinking", False) and _STATE.handler_label == "Gemma4":
            no_cot = ("Output only the final answer. Do not include any thinking "
                      "process, reasoning steps, analysis, numbered breakdowns of "
                      "your approach, or meta commentary about the task.")
            sys_text = f"{sys_text}\n\n{no_cot}" if sys_text else no_cot

        if sys_text:
            messages.append({"role": "system", "content": sys_text})

        content = [{"type": "text", "text": user_prompt}]
        if image is not None:
            for url in tensor_batch_to_data_urls(image):
                content.append({"type": "image_url", "image_url": {"url": url}})
        messages.append({"role": "user", "content": content})

        if mm.processing_interrupted():
            raise mm.InterruptProcessingException()

        print(f"{LOG} Generating (seed={seed})...")
        try:
            result = _STATE.llm.create_chat_completion(
                messages=messages,
                max_tokens=text_max_tokens,
                top_p=top_p,
                top_k=top_k,
                temperature=temperature,
                repeat_penalty=repeat_penalty,
                seed=seed & 0x7FFFFFFF,  # llama.cpp expects int32
            )
            text = result["choices"][0]["message"]["content"] or ""
        finally:
            if unload_after_generation:
                print(f"{LOG} Unloading llama.cpp...")
                _STATE.unload()

        text = strip_reasoning(text)
        print(f"{LOG} Done ({len(text)} chars).")
        return (text,)


NODE_CLASS_MAPPINGS = {"EasyPromptVLM": EasyPromptVLM}
NODE_DISPLAY_NAME_MAPPINGS = {"EasyPromptVLM": "Easy Prompt VLM"}
