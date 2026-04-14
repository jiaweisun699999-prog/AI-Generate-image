#!/usr/bin/env python3
"""
Minimal ComfyUI client: tkinter + requests + websocket-client.
Load an API-format workflow JSON (ComfyUI → Save (API Format)), edit prompts & sampler, generate, preview.
"""

from __future__ import annotations

import copy
import io
import json
import queue
import sys
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from typing import Any

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk
except ImportError as e:
    raise SystemExit("tkinter is required (usually bundled with Python on Windows).") from e

try:
    import requests
except ImportError as e:
    raise SystemExit("Install requests: pip install -r requirements.txt") from e

try:
    import websocket
except ImportError as e:
    raise SystemExit("Install websocket-client: pip install -r requirements.txt") from e

from websocket._exceptions import (
    WebSocketConnectionClosedException,
    WebSocketTimeoutException,
)

try:
    from PIL import Image, ImageTk
except ImportError as e:
    raise SystemExit("Install Pillow: pip install Pillow") from e


# ---------------------------------------------------------------------------
# Workflow patching (heuristic: first CLIPTextEncode = positive, second = negative)
# ---------------------------------------------------------------------------

CHECKPOINT_CLASSES = frozenset({"CheckpointLoaderSimple", "CheckpointLoader"})

# Keys that are not workflow nodes (seen in full-page exports)
_META_TOP_KEYS = frozenset(
    {"extra", "last_node_id", "last_link_id", "version", "config", "groups", "definitions"}
)


def _strip_to_prompt_graph(d: dict[str, Any]) -> dict[str, Any]:
    """Keep only entries that look like API nodes: {class_type, inputs, ...}."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if k in _META_TOP_KEYS:
            continue
        if isinstance(v, dict) and "class_type" in v:
            out[str(k)] = v
    return out


def coerce_api_prompt(data: Any) -> dict[str, Any]:
    """
    ComfyUI API expects a flat map of node_id -> {class_type, inputs}.
    Exports may be wrapped as {"prompt": {...}} or mixed with extra/* metadata.
    """
    if not isinstance(data, dict):
        raise ValueError("工作流必须是 JSON 对象。")

    # LiteGraph / UI workflow (wrong for /prompt)
    if "nodes" in data and isinstance(data["nodes"], list):
        raise ValueError(
            "当前 JSON 是界面工作流格式（含 nodes 数组），不能用于 API。\n"
            "请改用：侧栏 Graph 菜单里的「导出 (API)」（不要选上面的「导出」）；\n"
            "或在经典画布开启开发者模式后使用「Save (API Format)」。\n"
            "导出后请重新在本程序中选择该 JSON。"
        )

    if "prompt" in data and isinstance(data["prompt"], dict):
        g = _strip_to_prompt_graph(data["prompt"])
        if len(g) >= 1:
            return g

    g = _strip_to_prompt_graph(data)
    if len(g) >= 1:
        return g

    raise ValueError(
        "无法从 JSON 中解析出 API 节点图（缺少带 class_type 的节点）。\n"
        "请使用「导出 (API)」或「Save (API Format)」，勿使用普通「导出」或整页 Save。"
    )


def patch_workflow(
    workflow: dict[str, Any],
    *,
    positive: str,
    negative: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    checkpoint: str | None,
) -> dict[str, Any]:
    wf = copy.deepcopy(workflow)

    clip_nodes = [
        (nid, n)
        for nid, n in wf.items()
        if isinstance(n, dict) and n.get("class_type") == "CLIPTextEncode"
    ]
    clip_nodes.sort(key=lambda x: int(x[0]) if x[0].isdigit() else 0)
    if len(clip_nodes) >= 1:
        clip_nodes[0][1].setdefault("inputs", {})["text"] = positive
    if len(clip_nodes) >= 2:
        clip_nodes[1][1].setdefault("inputs", {})["text"] = negative

    for _nid, n in wf.items():
        if not isinstance(n, dict):
            continue
        if n.get("class_type") == "KSampler":
            inp = n.setdefault("inputs", {})
            inp["seed"] = seed
            inp["steps"] = steps
            inp["cfg"] = cfg
            inp["sampler_name"] = sampler_name
            inp["scheduler"] = scheduler
            break

    for _nid, n in wf.items():
        if not isinstance(n, dict):
            continue
        if n.get("class_type") == "EmptyLatentImage":
            inp = n.setdefault("inputs", {})
            inp["width"] = width
            inp["height"] = height
            break

    if checkpoint and checkpoint.strip():
        ckpt = checkpoint.strip()
        for _nid, n in wf.items():
            if not isinstance(n, dict):
                continue
            if n.get("class_type") in CHECKPOINT_CLASSES:
                n.setdefault("inputs", {})["ckpt_name"] = ckpt
                break

    return wf


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def _base_http(url: str) -> str:
    u = url.strip().rstrip("/")
    if u.startswith("ws://"):
        return "http://" + u[5:]
    if u.startswith("wss://"):
        return "https://" + u[5:]
    return u


def _base_ws(url: str) -> str:
    u = url.strip().rstrip("/")
    if u.startswith("http://"):
        return "ws://" + u[7:]
    if u.startswith("https://"):
        return "wss://" + u[8:]
    if u.startswith("ws://") or u.startswith("wss://"):
        return u
    return "ws://" + u


def _format_http_error(status: int, body: str) -> str:
    low = body.lower()
    if status >= 500 and ("<!doctype" in low or "server got itself" in low or len(body) > 800):
        return (
            f"HTTP {status}：ComfyUI 服务端内部错误。\n"
            "网页里通常没有详细原因，请到运行 ComfyUI 的终端/控制台查看 Python 报错堆栈。\n"
            "常见原因：① 未使用 Save (API Format) ② 缺少自定义节点/模型 ③ 工作流与当前 ComfyUI 版本不兼容。"
        )
    try:
        err = json.loads(body)
        detail = err.get("error") or err.get("message") or body
    except Exception:
        detail = (body or "").strip() or "(empty body)"
    return f"HTTP {status}: {detail}"


def post_prompt(server: str, workflow: dict[str, Any], client_id: str) -> str:
    base = _base_http(server)
    r = requests.post(
        f"{base}/prompt",
        json={"prompt": workflow, "client_id": client_id},
        timeout=120,
    )
    if r.status_code >= 400:
        raise RuntimeError(_format_http_error(r.status_code, r.text))
    data = r.json()
    if "prompt_id" not in data:
        raise RuntimeError(f"Unexpected /prompt response: {data}")
    return str(data["prompt_id"])


def fetch_history(server: str, prompt_id: str) -> dict[str, Any]:
    base = _base_http(server)
    r = requests.get(f"{base}/history/{urllib.parse.quote(prompt_id)}", timeout=60)
    r.raise_for_status()
    return r.json()


def fetch_image_bytes(
    server: str,
    filename: str,
    subfolder: str = "",
    typ: str = "output",
) -> bytes:
    base = _base_http(server)
    r = requests.get(
        f"{base}/view",
        params={"filename": filename, "subfolder": subfolder, "type": typ},
        timeout=120,
    )
    r.raise_for_status()
    return r.content


@dataclass
class CollectedImage:
    filename: str
    subfolder: str
    typ: str


def collect_images_from_history(server: str, prompt_id: str) -> list[CollectedImage]:
    hist = fetch_history(server, prompt_id)
    entry = hist.get(prompt_id) or next(iter(hist.values()), None)
    if not entry:
        return []
    out: list[CollectedImage] = []
    outputs = entry.get("outputs") or {}
    for _node_id, node_out in outputs.items():
        if not isinstance(node_out, dict):
            continue
        for img in node_out.get("images") or []:
            if not isinstance(img, dict):
                continue
            fn = img.get("filename")
            if not fn:
                continue
            out.append(
                CollectedImage(
                    filename=str(fn),
                    subfolder=str(img.get("subfolder") or ""),
                    typ=str(img.get("type") or "output"),
                )
            )
    return out


def history_has_output_for_prompt(server: str, prompt_id: str) -> bool:
    try:
        return len(collect_images_from_history(server, prompt_id)) > 0
    except Exception:
        return False


# Tk PhotoImage 过大可能异常，预览最长边限制（复制/导出仍用原图）
_DISPLAY_MAX_EDGE = 4096


def _pil_to_clipboard_dib(im: Image.Image) -> str | None:
    """Windows: 将 RGB 图像以 DIB 放入剪贴板。成功返回 None，失败返回说明文字。"""
    if sys.platform != "win32":
        return "复制图片到剪贴板目前仅支持 Windows；请使用「导出图片」。"
    try:
        import win32clipboard
    except ImportError:
        return "复制需要安装 pywin32：pip install pywin32"
    rgb = im.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, "BMP")
    dib = buf.getvalue()[14:]
    try:
        win32clipboard.OpenClipboard()
        try:
            win32clipboard.EmptyClipboard()
            win32clipboard.SetClipboardData(win32clipboard.CF_DIB, dib)
        finally:
            win32clipboard.CloseClipboard()
    except Exception as e:
        return str(e)
    return None


# ---------------------------------------------------------------------------
# WebSocket runner (thread)
# ---------------------------------------------------------------------------


def run_generation(
    server: str,
    workflow: dict[str, Any],
    client_id: str,
    msg_queue: queue.Queue,
) -> None:
    """
    必须先连 WebSocket 再 POST /prompt，否则会漏掉完成消息，recv() 会一直卡住。
    recv 设超时并轮询 /history，避免漏消息或断线后无结果。
    """

    def put(t: str, **kw: Any) -> None:
        msg_queue.put({"type": t, **kw})

    ws_url = f"{_base_ws(server)}/ws?clientId={urllib.parse.quote(client_id)}"
    ws: Any = None
    try:
        ws = websocket.create_connection(ws_url, timeout=30)
        ws.settimeout(2.0)
    except Exception as e:
        put(
            "error",
            message=f"无法连接 WebSocket（请确认 ComfyUI 已启动且地址正确）: {e}",
        )
        return

    try:
        prompt_id = post_prompt(server, workflow, client_id)
        put("submitted", prompt_id=prompt_id)
    except Exception as e:
        put("error", message=str(e))
        try:
            ws.close()
        except Exception:
            pass
        return

    pid = str(prompt_id)
    deadline = time.monotonic() + 45 * 60

    try:
        while time.monotonic() < deadline:
            try:
                raw = ws.recv()
            except WebSocketTimeoutException:
                if history_has_output_for_prompt(server, pid):
                    put("success", prompt_id=pid)
                    return
                continue
            except WebSocketConnectionClosedException:
                if history_has_output_for_prompt(server, pid):
                    put("success", prompt_id=pid)
                else:
                    put(
                        "error",
                        message="WebSocket 已断开，且未在记录中找到本次生成结果。",
                    )
                return
            except Exception as e:
                put("error", message=f"WebSocket: {e}")
                return

            if not raw:
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue

            typ = data.get("type")
            if typ == "progress":
                d = data.get("data") or {}
                put("progress", value=d.get("value"), max_v=d.get("max"))
            elif typ == "executing":
                d = data.get("data") or {}
                if d.get("node") is None and d.get("prompt_id") == pid:
                    put("success", prompt_id=pid)
                    return
            elif typ == "execution_success":
                d = data.get("data") or {}
                if d.get("prompt_id") == pid:
                    put("success", prompt_id=pid)
                    return
            elif typ == "execution_error":
                d = data.get("data") or {}
                if d.get("prompt_id") == pid:
                    put(
                        "error",
                        message=str(
                            d.get("exception_message")
                            or d.get("exception_type")
                            or d
                        ),
                    )
                    return
    finally:
        try:
            ws.close()
        except Exception:
            pass

    if history_has_output_for_prompt(server, pid):
        put("success", prompt_id=pid)
    else:
        put(
            "error",
            message="等待超时：仍未检测到完成。请查看 ComfyUI 是否在跑图、队列是否堵塞。",
        )


# ---------------------------------------------------------------------------
# Tk UI
# ---------------------------------------------------------------------------


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("ComfyUI 轻量客户端")
        self.geometry("1000x880")
        self.minsize(720, 560)

        self.server_var = tk.StringVar(value="http://127.0.0.1:8188")
        self.workflow_path = tk.StringVar(value="")
        self.workflow_data: dict[str, Any] | None = None

        self.width_var = tk.IntVar(value=832)
        self.height_var = tk.IntVar(value=1216)
        self.seed_var = tk.StringVar(value="402489713397283")
        self.steps_var = tk.IntVar(value=30)
        self.cfg_var = tk.StringVar(value="5.0")
        self.sampler_var = tk.StringVar(value="dpmpp_2m")
        self.scheduler_var = tk.StringVar(value="karras")
        self.checkpoint_var = tk.StringVar(value="")

        self._photo: ImageTk.PhotoImage | None = None
        self._pil_full: Image.Image | None = None
        self._queue: queue.Queue = queue.Queue()
        self._gen_thread: threading.Thread | None = None
        self._logged_seed_hint = False

        self._build()
        self.after(100, self._drain_queue)

    def _build(self) -> None:
        outer = ttk.Frame(self)
        outer.pack(fill=tk.BOTH, expand=True)

        self._main_canvas = tk.Canvas(outer, highlightthickness=0)
        main_vsb = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=self._main_canvas.yview)
        self._main_canvas.configure(yscrollcommand=main_vsb.set)
        main_vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self._main_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._scrollable_frame = ttk.Frame(self._main_canvas, padding=8)
        self._main_canvas_window = self._main_canvas.create_window(
            (0, 0), window=self._scrollable_frame, anchor=tk.NW
        )
        self._scrollable_frame.bind("<Configure>", self._on_scrollable_frame_configure)
        self._main_canvas.bind("<Configure>", self._on_main_canvas_configure)

        self.bind_all("<MouseWheel>", self._on_main_mousewheel)
        if sys.platform not in ("win32", "darwin"):
            self.bind_all("<Button-4>", self._on_main_linux_scroll)
            self.bind_all("<Button-5>", self._on_main_linux_scroll)

        row1 = ttk.Frame(self._scrollable_frame)
        row1.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row1, text="ComfyUI 地址").pack(side=tk.LEFT)
        ttk.Entry(row1, textvariable=self.server_var, width=42).pack(
            side=tk.LEFT, padx=(6, 12)
        )

        row2 = ttk.Frame(self._scrollable_frame)
        row2.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row2, text="工作流 API JSON").pack(side=tk.LEFT)
        ttk.Entry(row2, textvariable=self.workflow_path, width=56).pack(
            side=tk.LEFT, padx=6, fill=tk.X, expand=True
        )
        ttk.Button(row2, text="浏览…", command=self._browse_workflow).pack(side=tk.LEFT)

        params = ttk.LabelFrame(self._scrollable_frame, text="参数", padding=6)
        params.pack(fill=tk.X, pady=(0, 6))

        g1 = ttk.Frame(params)
        g1.pack(fill=tk.X)
        ttk.Label(g1, text="宽").grid(row=0, column=0, sticky=tk.W)
        ttk.Spinbox(g1, from_=64, to=4096, textvariable=self.width_var, width=8).grid(
            row=0, column=1, padx=(4, 16)
        )
        ttk.Label(g1, text="高").grid(row=0, column=2, sticky=tk.W)
        ttk.Spinbox(g1, from_=64, to=4096, textvariable=self.height_var, width=8).grid(
            row=0, column=3, padx=4
        )

        g2 = ttk.Frame(params)
        g2.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(g2, text="种子").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(g2, textvariable=self.seed_var, width=18).grid(
            row=0, column=1, padx=(4, 4)
        )
        ttk.Button(g2, text="随机", width=5, command=self._random_seed).grid(
            row=0, column=2, padx=(0, 10)
        )
        ttk.Label(g2, text="步数").grid(row=0, column=3, sticky=tk.W)
        ttk.Spinbox(g2, from_=1, to=150, textvariable=self.steps_var, width=6).grid(
            row=0, column=4, padx=4
        )
        ttk.Label(g2, text="CFG").grid(row=0, column=5, sticky=tk.W, padx=(12, 0))
        ttk.Entry(g2, textvariable=self.cfg_var, width=6).grid(row=0, column=6, padx=4)

        g3 = ttk.Frame(params)
        g3.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(g3, text="采样器").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(g3, textvariable=self.sampler_var, width=16).grid(
            row=0, column=1, padx=(4, 12)
        )
        ttk.Label(g3, text="调度器").grid(row=0, column=2, sticky=tk.W)
        ttk.Entry(g3, textvariable=self.scheduler_var, width=12).grid(
            row=0, column=3, padx=4
        )

        g4 = ttk.Frame(params)
        g4.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(g4, text="Checkpoint（可选覆盖）").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(g4, textvariable=self.checkpoint_var, width=52).grid(
            row=0, column=1, columnspan=3, sticky=tk.W, padx=(4, 0)
        )

        ttk.Label(self._scrollable_frame, text="正面提示词").pack(anchor=tk.W)
        self.pos_txt = scrolledtext.ScrolledText(self._scrollable_frame, height=5, wrap=tk.WORD)
        self.pos_txt.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(self._scrollable_frame, text="负面提示词").pack(anchor=tk.W)
        self.neg_txt = scrolledtext.ScrolledText(self._scrollable_frame, height=4, wrap=tk.WORD)
        self.neg_txt.pack(fill=tk.X, pady=(0, 6))

        btn_row = ttk.Frame(self._scrollable_frame)
        btn_row.pack(fill=tk.X, pady=(0, 6))
        self.gen_btn = ttk.Button(btn_row, text="生成", command=self._on_generate)
        self.gen_btn.pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(
            btn_row, mode="determinate", length=280, maximum=100
        )
        self.progress.pack(side=tk.LEFT, padx=(12, 0))
        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(btn_row, textvariable=self.status_var).pack(side=tk.LEFT, padx=(12, 0))

        preview = ttk.LabelFrame(
            self._scrollable_frame,
            text="预览（整页右侧/滚轮可上下滑动；过宽图会缩至窗口宽度）",
            padding=4,
        )
        preview.pack(fill=tk.X, pady=(0, 6))

        prev_tool = ttk.Frame(preview)
        prev_tool.pack(fill=tk.X, pady=(0, 4))
        self.copy_img_btn = ttk.Button(
            prev_tool, text="复制图片", command=self._copy_image, state=tk.DISABLED
        )
        self.copy_img_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.export_img_btn = ttk.Button(
            prev_tool, text="导出图片…", command=self._export_image, state=tk.DISABLED
        )
        self.export_img_btn.pack(side=tk.LEFT)

        self.preview_label = ttk.Label(preview, background="#2b2b2b")
        self.preview_label.pack(anchor=tk.NW)

        self.log = scrolledtext.ScrolledText(
            self._scrollable_frame, height=5, wrap=tk.WORD, state=tk.DISABLED
        )
        self.log.pack(fill=tk.X, pady=(0, 0))

    def _on_main_canvas_configure(self, event: tk.Event) -> None:
        self._main_canvas.itemconfigure(self._main_canvas_window, width=event.width)

    def _on_scrollable_frame_configure(self, _event: tk.Event) -> None:
        self._main_canvas.configure(scrollregion=self._main_canvas.bbox("all"))

    _SKIP_MAIN_WHEEL = frozenset(
        {
            "Text",
            "TSpinbox",
            "Spinbox",
            "TCombobox",
            "Scale",
            "TScale",
            "Listbox",
        }
    )

    @classmethod
    def _wheel_should_scroll_main(cls, event: tk.Event) -> bool:
        """多行文本、下拉、滑块、微调框等由控件自己处理滚轮；其余区域滚主画布。"""
        w: Any = event.widget
        while w is not None:
            if w.winfo_class() in cls._SKIP_MAIN_WHEEL:
                return False
            w = w.master
        return True

    def _on_main_mousewheel(self, event: tk.Event) -> None:
        if not self._wheel_should_scroll_main(event):
            return
        if sys.platform == "darwin":
            self._main_canvas.yview_scroll(int(-event.delta), "units")
        else:
            self._main_canvas.yview_scroll(int(-event.delta // 120), "units")

    def _on_main_linux_scroll(self, event: tk.Event) -> None:
        if not self._wheel_should_scroll_main(event):
            return
        if event.num == 4:
            self._main_canvas.yview_scroll(-1, "units")
        elif event.num == 5:
            self._main_canvas.yview_scroll(1, "units")

    def _refresh_main_scrollregion(self) -> None:
        self.update_idletasks()
        self._main_canvas.configure(scrollregion=self._main_canvas.bbox("all"))

    def _set_preview_from_pil(self, im: Image.Image, status_info: str, log_line: str) -> None:
        self._pil_full = im.copy()
        disp = im.copy()
        w, h = disp.size
        if max(w, h) > _DISPLAY_MAX_EDGE:
            disp.thumbnail((_DISPLAY_MAX_EDGE, _DISPLAY_MAX_EDGE), Image.Resampling.LANCZOS)

        self.update_idletasks()
        cw = self._main_canvas.winfo_width()
        if cw <= 20:
            cw = 960
        max_w = max(cw - 48, 320)
        if disp.width > max_w:
            ratio = max_w / disp.width
            disp = disp.resize(
                (int(max_w), max(1, int(disp.height * ratio))),
                Image.Resampling.LANCZOS,
            )

        self._photo = ImageTk.PhotoImage(disp)
        self.preview_label.configure(image=self._photo)
        self.preview_label.image = self._photo
        self.copy_img_btn.configure(state=tk.NORMAL)
        self.export_img_btn.configure(state=tk.NORMAL)

        self._refresh_main_scrollregion()
        self.after(80, self._scroll_to_preview_bottom)

        self.status_var.set(status_info)
        self._log(log_line)

    def _scroll_to_preview_bottom(self) -> None:
        self._refresh_main_scrollregion()
        self._main_canvas.yview_moveto(1.0)

    def _random_seed(self) -> None:
        self.seed_var.set(str(uuid.uuid4().int % (2**31)))

    def _copy_image(self) -> None:
        if self._pil_full is None:
            return
        err = _pil_to_clipboard_dib(self._pil_full)
        if err:
            messagebox.showwarning("复制", err)
        else:
            self._log("已复制图片到剪贴板（可在画图、Word、微信等中粘贴）")

    def _export_image(self) -> None:
        if self._pil_full is None:
            return
        path = filedialog.asksaveasfilename(
            title="导出图片",
            defaultextension=".png",
            filetypes=[
                ("PNG", "*.png"),
                ("JPEG", "*.jpg;*.jpeg"),
                ("WebP", "*.webp"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        try:
            im = self._pil_full
            low = path.lower()
            if low.endswith((".jpg", ".jpeg")):
                im.convert("RGB").save(path, quality=95)
            elif low.endswith(".webp"):
                im.save(path, format="WEBP", quality=90)
            else:
                im.save(path)
            self._log(f"已导出: {path}")
        except OSError as e:
            messagebox.showerror("导出失败", str(e))

    def _log(self, text: str) -> None:
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, text + "\n")
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)

    def _browse_workflow(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 API 格式工作流 JSON",
            filetypes=[("JSON", "*.json"), ("All", "*.*")],
        )
        if path:
            self.workflow_path.set(path)
            self._load_workflow_file(path)

    def _load_workflow_file(self, path: str) -> None:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except OSError as e:
            messagebox.showerror("错误", f"无法读取文件:\n{e}")
            return
        except json.JSONDecodeError as e:
            messagebox.showerror("错误", f"JSON 无效:\n{e}")
            return
        try:
            self.workflow_data = coerce_api_prompt(data)
        except ValueError as e:
            messagebox.showerror("工作流格式错误", str(e))
            self.workflow_data = None
            return
        self._log(f"已加载 API 工作流: {path}（{len(self.workflow_data)} 个节点）")

    def _parse_seed(self) -> int:
        s = self.seed_var.get().strip()
        if not s:
            return int(uuid.uuid4().int % (2**31))
        try:
            return int(s)
        except ValueError:
            raise ValueError("种子必须是整数。") from None

    def _on_generate(self) -> None:
        if self._gen_thread and self._gen_thread.is_alive():
            messagebox.showinfo("请稍候", "正在生成中。")
            return
        if not self.workflow_data:
            messagebox.showwarning("提示", "请先选择 API 格式工作流 JSON。")
            return
        try:
            seed = self._parse_seed()
            cfg = float(self.cfg_var.get().strip().replace(",", "."))
        except ValueError as e:
            messagebox.showerror("参数错误", str(e))
            return

        wf = patch_workflow(
            self.workflow_data,
            positive=self.pos_txt.get("1.0", tk.END).strip(),
            negative=self.neg_txt.get("1.0", tk.END).strip(),
            width=int(self.width_var.get()),
            height=int(self.height_var.get()),
            seed=seed,
            steps=int(self.steps_var.get()),
            cfg=cfg,
            sampler_name=self.sampler_var.get().strip(),
            scheduler=self.scheduler_var.get().strip(),
            checkpoint=self.checkpoint_var.get().strip() or None,
        )

        self.gen_btn.configure(state=tk.DISABLED)
        self.status_var.set("提交中…")
        self.progress["value"] = 0
        client_id = str(uuid.uuid4())

        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        def worker() -> None:
            run_generation(self.server_var.get().strip(), wf, client_id, self._queue)

        self._gen_thread = threading.Thread(target=worker, daemon=True)
        self._gen_thread.start()

    def _drain_queue(self) -> None:
        try:
            while True:
                msg = self._queue.get_nowait()
                self._handle_msg(msg)
        except queue.Empty:
            pass
        self.after(100, self._drain_queue)

    def _handle_msg(self, msg: dict[str, Any]) -> None:
        t = msg.get("type")
        if t == "submitted":
            pid = msg.get("prompt_id", "")
            self.status_var.set(f"已提交 prompt_id={pid}")
            self._log(f"已提交: {pid}")
            if not self._logged_seed_hint:
                self._logged_seed_hint = True
                self._log(
                    "提示：种子与提示词都不变时，出图会与上次相同（正常现象）。需要变化请改提示词或点「随机」。"
                )
        elif t == "progress":
            v = msg.get("value")
            m = msg.get("max_v")
            if isinstance(v, (int, float)) and isinstance(m, (int, float)) and m > 0:
                self.progress["maximum"] = int(m)
                self.progress["value"] = int(v)
                self.status_var.set(f"采样 {int(v)}/{int(m)}")
        elif t == "success":
            pid = str(msg.get("prompt_id", ""))
            self.status_var.set("完成，正在取图…")
            self._fetch_and_show_images(pid)
            self.gen_btn.configure(state=tk.NORMAL)
        elif t == "error":
            self.gen_btn.configure(state=tk.NORMAL)
            self.status_var.set("出错")
            err = str(msg.get("message", "未知错误"))
            self._log(f"错误: {err}")
            messagebox.showerror("生成失败", err)

    def _fetch_and_show_images(self, prompt_id: str) -> None:
        server = self.server_var.get().strip()
        images: list[CollectedImage] = []
        last_err: str | None = None
        for attempt in range(12):
            try:
                images = collect_images_from_history(server, prompt_id)
            except Exception as e:
                last_err = str(e)
                self._log(f"读取 history（第 {attempt + 1} 次）: {e}")
                images = []
            if images:
                break
            time.sleep(0.3)

        if last_err and not images:
            self._log(f"读取 history 失败: {last_err}")

        if not images:
            self._log("history 中未找到图片；请确认工作流含 Save Image 或会写出 images 的节点。")
            self.status_var.set("完成（未找到输出图）")
            return

        # Show last image (often Save Image)
        last = images[-1]
        try:
            raw = fetch_image_bytes(server, last.filename, last.subfolder, last.typ)
        except Exception as e:
            self._log(f"下载图片失败: {e}")
            messagebox.showerror("取图失败", str(e))
            return

        try:
            im = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as e:
            self._log(f"解析图片失败: {e}")
            return

        self._set_preview_from_pil(
            im,
            status_info=f"完成: {last.filename}",
            log_line=f"已显示: {last.filename}（可滚动预览；复制/导出为完整分辨率）",
        )


def main() -> None:
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
