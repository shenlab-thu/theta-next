# Theta-Next ($\Theta^+$)：参数流形与新一代权重空间读写基座

<p align="center">
  <b>新一代 Theta 权重空间基础模型的理论重构与 70B+ 大模型保基座工程实现</b><br/>
  <a href="README.md">English README</a> ·
  <a href="../../releases/latest"><b>📕 下载中文版 300 页定本专著 PDF</b></a> ·
  <a href="../../releases/latest"><b>📘 Download English 300p Monograph PDF</b></a> ·
  <a href="notebooks/Theta_Next_60s_Interactive_Demo.ipynb"><b>⚡ 60 秒交互式实验 Notebook</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/%E5%8F%8C%E8%AF%AD%E4%B8%93%E8%91%97-2%20%C3%97%20300%20%E9%A1%B5%20ISO%20A4-1F3B63?style=flat-square" alt="双语300页专著"/>
  <img src="https://img.shields.io/badge/%E4%BB%A3%E7%A0%81%E6%AD%A3%E4%BA%A4%E9%AA%8C%E7%9C%9F-816%2F816%20%E4%B8%89%E7%A7%8D%E5%AD%90%20PASS-1C6E7D?style=flat-square" alt="816/816 PASS"/>
  <img src="https://img.shields.io/badge/%E5%8D%95%E5%8D%A1%E6%94%B9%E5%86%99%E4%B8%8A%E9%99%90-24GB%20%E6%98%BE%E5%8D%A1%E6%B5%81%E5%BC%8F%E7%BC%96%E8%BE%91%2070B-9E732F?style=flat-square" alt="70B单卡流式"/>
  <img src="https://img.shields.io/badge/License-MIT-A33327?style=flat-square" alt="MIT License"/>
</p>

<p align="center">
  <img src="assets/cover_zh.png" width="44%" alt="中文版300页专著封面"/>
  &nbsp;&nbsp;&nbsp;
  <img src="assets/cover_en.png" width="44%" alt="英文版300页专著封面"/>
</p>

## 项目背景与核心突破

2026 年 12 月 8 日，Weight Space Labs 与瑞士圣加仑大学开源了第一代权重空间基础模型 **[Theta](https://weightspacelabs.ai/theta/)**（[`weightspacelabs/theta`](https://github.com/weightspacelabs/theta)，[`theta-3B`](https://huggingface.co/weightspacelabs/theta-3B)，`200M / 1B / 3B`，MIT 协议），在 `50,000` 个开源模型（约 `1700 亿` 权重词元）上预训练，首次验证了“直接把神经网络权重作为连续可微模态进行读写与优化”。

然而，将第一代架构推向日常 `7B–70B+` 大模型后训练与无损行为改写时，横亘着六道底层瓶颈：**等 $R^2=0.87$ 下的曲率失明（导致官方 `ViT-S` 直接解码从 `79.4%` 坍缩至 `0.8%`）**、**平面 `256` 维行切片序列爆炸（`7B` 模型膨胀至 `2734 万` 词元且含 `25%–43.75%` 零填充与 `2048` 跨窗相位断裂）**、**指数级置换与连续 `GL`/RoPE/GQA 规范对称冗余**、**128 维高斯薄球壳直线插值坍缩（偏离训练球壳 `4.77σ`）**、**无保护编辑对基座推理能力的附带损伤**，以及**同源生成—自评耦合在递归自演进中的失控发散**。

本仓库开源 **Theta-Next ($\Theta^+$)** 的完整六环理论重构、**双后端（零重依赖 NumPy/SciPy + PyTorch GPU 张量）核心参考算子库（`theta_next/`）**、**816/816 三种子正交验证套件**，以及配套发行的**中英双本精确 300 页 ISO A4 学术与工程专著**（书中每一处跨领域数学概念后均紧附平实直观的“为什么必须用它”通俗工程阐释）。

## 10 秒本地一键复现（免大体积下载）

无需预先下载数 GB 的 GPU 依赖，仅凭标准 `numpy` 与 `scipy` 即可在 5 秒内跑通核心算子自检与全部 `816/816` 项正交代码检验（安装 `torch` 后自动启用 PyTorch GPU 张量算子模块）：

```bash
git clone https://github.com/shenlab-thu/theta-next.git
cd theta-next
pip install -e .

# 1. 运行核心算子与 36 字节 .tnxt 二进制协议 CI 自检 (< 1 秒)
theta-next selfcheck
python -m unittest discover -s tests -v

# 2. 完整复现全书 816/816 项三种子 (20261208 / 20261209 / 20261210) 正交代码检验
python verification/run_all_816_checks.py
```

## 六大核心跃迁：第一代 `wsl-theta` vs. 新一代 `Theta-Next`

| 核心维度 | 第一代 `Theta` (`wsl-theta`, 2026.12) | `Theta-Next` ($\Theta^+$) 升维架构 | 实测代码核验收益 |
| :--- | :--- | :--- | :--- |
| **1. 对称规范消歧** | 直接读取原始神经元行序与 LoRA 因子 | **零数据 `STC` 谱传输消歧**：折叠 RMSNorm、平衡 SwiGLU、薄 SVD 定锚 LoRA、适配 RoPE 与 GQA 花环积 | `54.29` 缩放与 `48.98` 因子伪距离坍缩至 **`< 2e-13`**；插值中点坍缩降低 **`8.93×`** |
| **2. 功能曲率度量** | 批内各向同性欧氏权重 MSE ($R^2$) | **`KCFM` 双侧克罗内克曲率白化** + 16 探针白噪声反向注水比特分配 | 同秩预算下功能重构损失压降 **`14.53×`**，曲率存储压缩 **`8,192×`** |
| **3. 双轨谱分词主干** | `256` 维行切片 + 尾部补零 + `2048` 孤立滑窗 | **`BD-STT` 基座—差分双轨谱块** + 离群通道剥离 + `DCT-II` 零补零 + **`TA-HAT` 全局残差总线** | `7B` 活跃序列 **`2734 万 → 17,920`**（缩减 **`1,525.9×`**）；全网注意力计算省 **`15.46×`** |
| **4. 超球面流匹配** | 欧氏 $\mathbb{R}^{128}$ 瓶颈 + 事后 $\sqrt{128}$ 球壳修补 | **原生超球面流形 $R\mathbb{S}^{d_z-1}$** + 二阶测地流匹配 `RGFM` + `Muon-NS5` + 128 微块 `FP8` `.tnxt` | 大圆测地插值 **`0.00σ`** 漂移；隐空间精炼残差降 **`217×`**；`FP8` 精细差分失真降 **`19.97×`** |
| **5. 大模型外科改写** | 仅限 `< 3B` 小模型全量驻留显存 | **零回放 `BINLS` 二阶零空间回缩** + **`CBVA` 正交行为旋钮** + **核外双缓冲流式 `70B` 引擎** | 零回放样本抑制基座损伤 **`4.43×10⁸` 倍**；**`9.37 GiB` 峰值显存**在单张 `24GB` 显卡改写 **`70B` 大模型** |
| **6. 免疫与受控自演进** | 无抗混淆血统鉴伪与只读隔离校验 | **规范不变跨层回路迹取证** + **无触发词 `MP+IPR` 后门谱净化** + **`0444` 只读隔离 `OGE-TRL`** | 五重混淆伪装下 **`41.86σ`** 血统分离度；未知木马增益削减 **`98.64%`**；**`40/40`** 轮严格单调不退步 |

## 实测原理图精选（源自书中 24 幅双联纯矢量图）

<p align="center">
  <img src="assets/fig01_token_vram_wall.png" width="48%" alt="词元粒度与显存墙"/>
  <img src="assets/fig07_curvature_trap.png" width="48%" alt="等R2曲率失明与2500倍损失极差"/>
</p>
<p align="center">
  <img src="assets/fig21_streaming_70b.png" width="48%" alt="9.37 GiB单卡流式改写70B大模型"/>
  <img src="assets/fig23_ogetrl_ratchet.png" width="48%" alt="OGE-TRL受控单调自演进棘轮"/>
</p>

## 下载双语 300 页定本专著

请前往本仓库右侧 **[Releases](../../releases/latest)** 页面高速下载完整纯矢量精排 PDF：
- 📘 **English Edition (300 Pages, ISO A4)**：`Theta_Next_Parameter_Manifolds_and_the_Read_Write_Foundation_300p_Monograph.pdf`
- 📕 **中文定本（300 页，ISO A4）**：`参数流形与读写基座_新一代权重空间基础模型Theta-Next理论重构与大模型工程实现.pdf`

## 致谢与引用

本项目向 Weight Space Labs 与圣加仑大学团队开源第一代 **[Theta](https://weightspacelabs.ai/theta/)**（[GitHub](https://github.com/weightspacelabs/theta) / [Hugging Face](https://huggingface.co/weightspacelabs/theta-3B)）的开创性工作致敬。若本项目或专著对您的研究与工程实践有所启发，欢迎点击右上角 **Star** 并引用本仓库（右侧栏 `Cite this repository`）。
