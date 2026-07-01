"""
🔥 火情检测系统 - Gradio 网页应用
启动: python app.py
"""
import sys
from pathlib import Path

# 修复 Windows GBK 编码问题
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
import gradio as gr
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    MODEL_DIR, CLASS_NAMES, INFERENCE_CONF, INFERENCE_IOU
)

# ============================================================
# 设备检测
# ============================================================
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"🖥  推理设备: {DEVICE}")

# ============================================================
# 加载模型
# ============================================================
MODEL_PATH = MODEL_DIR / "best.pt"
model = None

if MODEL_PATH.exists():
    model = YOLO(str(MODEL_PATH))
    print(f"✅ 模型已加载: {MODEL_PATH}")
else:
    print(f"⚠ 未找到训练好的模型 ({MODEL_PATH})")
    print("  将使用 YOLOv8n 预训练权重（通用目标检测，非火情专用）")
    model = YOLO("yolov8n.pt")


# ============================================================
# 检测函数
# ============================================================
def detect_fire(image, conf_threshold):
    """
    对上传图片执行火情检测

    Args:
        image: numpy array (RGB), Gradio 上传的图片
        conf_threshold: 置信度阈值

    Returns:
        annotated_image: 标注后的图片 (RGB)
        results_table: 检测结果表格 (list of lists)
        summary: 汇总文本
    """
    if image is None:
        return None, [], "⚠ 请先上传图片"

    # 执行推理
    results = model.predict(
        source=image,
        conf=conf_threshold,
        iou=INFERENCE_IOU,
        device=DEVICE,
        verbose=False,
    )

    result = results[0]
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        summary = "✅ 未检测到火情"
        return image, [], summary

    # 解析检测结果
    table_data = []
    for i, box in enumerate(boxes, 1):
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        confidence = float(box.conf[0])
        class_id = int(box.cls[0])
        class_name = CLASS_NAMES.get(class_id, f"class_{class_id}")

        table_data.append([
            i,
            class_name,
            f"{confidence:.2%}",
            f"({x1:.0f}, {y1:.0f})",
            f"({x2:.0f}, {y2:.0f})",
        ])

    # 绘制检测框
    annotated = result.plot()  # BGR
    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    # 汇总信息
    fire_count = len(boxes)
    avg_conf = np.mean([float(b.conf[0]) for b in boxes])
    summary = (
        f"🔥 **检测到火情！**\n\n"
        f"- 检测框数量: **{fire_count}**\n"
        f"- 平均置信度: **{avg_conf:.1%}**\n"
        f"- 最高置信度: **{max(float(b.conf[0]) for b in boxes):.1%}**"
    )

    return annotated, table_data, summary


# ============================================================
# 构建 Gradio 界面
# ============================================================
CSS = """
.main-title {
    text-align: center;
    background: linear-gradient(135deg, #ff6b35, #d32f2f);
    color: white;
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 20px;
}
.main-title h1 {
    font-size: 2em;
    margin: 0;
}
.warning-box {
    background: #fff3cd;
    border: 2px solid #ffc107;
    border-radius: 8px;
    padding: 12px;
    text-align: center;
    margin-bottom: 15px;
}
footer {
    text-align: center;
    color: #999;
    margin-top: 20px;
}
"""


def create_app():
    with gr.Blocks(title="🔥 火情检测系统") as demo:
        # 标题
        gr.HTML("""
        <div class="main-title">
            <h1>🔥 火情检测系统</h1>
            <p style="margin:5px 0; opacity:0.9;">基于 YOLOv8 · 深度学习火焰检测</p>
        </div>
        """)

        # 模型状态提示
        if not MODEL_PATH.exists():
            gr.HTML("""
            <div class="warning-box">
                ⚠ <b>未找到火情专用模型</b> — 当前使用通用 YOLOv8n 预训练权重。
                如需火情专用检测，请先运行: <code>python scripts/train_model.py</code>
            </div>
            """)

        with gr.Row():
            # ------ 左侧：输入区 ------
            with gr.Column(scale=1):
                gr.Markdown("### 📤 上传图片")
                input_image = gr.Image(
                    label="选择图片",
                    type="numpy",
                    sources=["upload", "clipboard"],
                )

                conf_slider = gr.Slider(
                    minimum=0.05,
                    maximum=0.95,
                    value=INFERENCE_CONF,
                    step=0.05,
                    label="🎯 置信度阈值",
                    info="值越低检测越灵敏（可能误检），越高越严格（可能漏检）",
                )

                detect_btn = gr.Button(
                    "🔍 开始检测",
                    variant="primary",
                    size="lg",
                )

                gr.Markdown("---")
                gr.Markdown("""
                **使用说明:**
                1. 点击上方区域上传图片
                2. 调节置信度阈值
                3. 点击「开始检测」
                4. 查看右侧检测结果

                **支持格式:** JPG, PNG, JPEG
                """)

            # ------ 右侧：结果区 ------
            with gr.Column(scale=1):
                gr.Markdown("### 📊 检测结果")
                output_image = gr.Image(
                    label="检测结果",
                    type="numpy",
                    format="png",
                )

                summary_text = gr.Markdown("⏳ 等待检测...")

                results_table = gr.Dataframe(
                    headers=["序号", "类别", "置信度", "左上角", "右下角"],
                    label="📋 检测详情",
                    interactive=False,
                )

        # 绑定事件
        detect_btn.click(
            fn=detect_fire,
            inputs=[input_image, conf_slider],
            outputs=[output_image, results_table, summary_text],
        )

        # 页脚
        gr.HTML("""
        <footer>
            <hr>
            <p>🔥 Fire Detection System · Powered by YOLOv8 + Gradio</p>
        </footer>
        """)

    return demo


# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    import urllib.request
    import threading
    import time

    demo = create_app()

    for port in range(7860, 7870):
        try:
            print(f"\n{'='*50}")
            print(f"  Fire Detection System Ready!")
            print(f"  >>>  http://127.0.0.1:{port}  <<<")
            print(f"  Press Ctrl+C to stop")
            print(f"{'='*50}\n")

            # 后台自检：等服务器就绪后验证连接
            def self_test(p):
                time.sleep(2)
                url = f"http://127.0.0.1:{p}"
                try:
                    urllib.request.urlopen(url, timeout=3)
                    print(f"\n[OK] Server reachable at: {url}")
                except Exception:
                    print(f"\n[WARN] Self-test failed at: {url}")
                    print("[WARN] Check firewall or port conflicts")

            threading.Thread(target=self_test, args=(port,), daemon=True).start()

            demo.launch(
                server_name="0.0.0.0",
                server_port=port,
                share=False,
                inbrowser=True,   # Gradio 自己打开浏览器，端口保证正确
                css=CSS,
                theme=gr.themes.Soft(primary_hue="red"),
            )
            break
        except OSError as e:
            if "10048" in str(e) or "busy" in str(e).lower():
                print(f"  Port {port} busy, trying {port + 1}...")
                continue
            if port == 7869:
                print(f"\nERROR: All ports 7860-7869 are busy.")
                print("Run: taskkill /F /IM python.exe   to clean up old processes")
                raise
            print(f"  Port {port} busy, trying {port + 1}...")
