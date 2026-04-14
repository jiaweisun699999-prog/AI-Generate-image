AI工作流-AI生图能力
1、下载工作流程序
下载地址：ComfyUI 官方 Windows 便携包（这是 NVIDIA 显卡专用版）。
解压：用 7-Zip 或 WinRAR 解压到 D 盘（路径别带中文）。
<img width="1987" height="217" alt="image" src="https://github.com/user-attachments/assets/e9c8c4de-febc-4095-9a67-9188fc92e02d" />

2、下载生图模型与搭建工作流
下载与配置模型模型下载：https://civitai.com/models/139562/realvisxl-v50?modelVersionId=789646
把你的 realvisxlV50_v40Bakedvae.safetensors 放到这个精准路径：
ComfyUI_windows_portable\ComfyUI\models\checkpoints\
<img width="2047" height="231" alt="image" src="https://github.com/user-attachments/assets/e03703b1-f5a8-47b0-bf4c-b36dc9baf3f7" />

运行程序
进入文件夹，双击 run_nvidia_gpu.bat。
等待黑窗口加载，直到自动弹出浏览器页面（通常是 http://127.0.0.1:8188）。
<img width="1524" height="188" alt="image" src="https://github.com/user-attachments/assets/d1ca9131-f251-405f-af39-7538f9ee1d16" />

搭建工作流
<img width="1446" height="832" alt="image" src="https://github.com/user-attachments/assets/96dc364b-a179-4cb1-b80d-ac58fa30ddaa" />


3、cursor生成客户端程序线上调用，也就是本仓库的git<img width="1005" height="469" alt="image" src="https://github.com/user-attachments/assets/12cbd03f-3690-47b6-98ba-92b6ec0707f1" />
<img width="941" height="839" alt="image" src="https://github.com/user-attachments/assets/14ecccda-e499-4d1e-9840-1cafc62e2692" />
