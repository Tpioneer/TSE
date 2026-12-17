# Focus 1 权重转换、流式对齐与双卡微调

2026-12-17 · 复现版本 Alkove 0.6.1 · [上游模型](https://huggingface.co/alkove-ai/alkove-focus-1) · [引擎格式](https://github.com/alkove-ai/alkove/blob/v0.6.1/crates/engine/FORMAT.md) · [注册处理](https://github.com/alkove-ai/alkove/blob/v0.6.1/crates/core/src/focus.rs)

**可以从公开推理权重开始微调。** 此前未发现官方训练工程。这里用独立实现将发布的 Focus 1 执行计划转为可反传的 PyTorch 模型。原始浮点训练权重、训练配方与优化器状态无法从量化推理文件恢复。下列训练结果属于小规模管线检查。

## 1. 转换后保留了什么

- [读取器](alk.py)只接受 SHA-256 为 `25028c1f9faf765ccab4076716b5e8a8e756cd7662babd2bc078951982df5ce4` 的 Focus 文件。按固定布局解包 355 个 FP32、182 个逐通道 INT8、67 个分块 4 位张量，转换成 FP32。
- [模型](model.py)共享一组参数执行 main、sample、split。将 GRU 门从 z/r/n 改排为 r/z/n，并转换矩阵方向。604 个张量共 2,149,097 个元素。592 个参数张量共 **2,147,477** 个可训练标量。窗函数、FFT 表、数值常量和 sample 中 6 个已折叠的加性向量作为 12 个固定 buffer 保留。参数划分是复现选择。
- [执行图](graph.py)将原生内存偏移、步长、拼接和状态搬移提前解析成 PyTorch 张量视图及索引。每次写入产生新张量，保留跨帧梯度。支持分组卷积与转置卷积、GRU、频向双向扫描、归一化、FFT、注册注意力和掩码重建等。三条计划分别有 323、362、534 条指令。部署图中的权重名 w0 等与原始张量索引对应，无法据此恢复作者的模块命名。
- 注册语音由官方 [Timbre](https://huggingface.co/alkove-ai/alkove-timbre-1) 生成冻结的 192 维声纹，训练时使用离线缓存。Focus 的 sample 分支用 PyTorch 重新计算 47 组 K/V，使用每四帧一组的注册特征，最后一组在第 185 帧，省略后面三个不参与计算的状态更新。完整模式需至少 1 秒有效语音。固定声纹与 K/V 后，混音处理完全由 PyTorch 完成。
- 模型实现覆盖固定注册、宽带输入、无额外门控的提取路径。SDK 的窄带补噪、输入增益、远场回退、动态注册与静音休眠策略没有移植。低比特反量化、标准 FFT 和浮点累加次序会影响数值。当前仅支持导出和训练 PyTorch 检查点，未实现回写 .alk。代码使用 PyTorch 2.7.1 的内部 GRU 接口，升级后应重跑验证。

## 2. Ubuntu 双卡服务器上的同段对齐

Windows 端仅整理代码和记录结果。实际转换、推理、单测、训练、恢复均在 Ubuntu 服务器执行。两张 NVIDIA RTX PRO 5000 Blackwell，每卡约 48 GiB，Python 3.11.18、torch 2.7.1+cu128、numpy 1.26.4、soundfile 0.12.1。比较时关闭 TF32。使用[之前的样例](../examples/source.json)，0 dB SIR，目标 1272，干扰 1462，采样率 16 kHz，长度 64,053 点。验证脚本检查混音 PCM 摘要。服务器上的官方完整 SDK 输出与 12 月 12 日存档逐点一致。

| 路径 | PyTorch 对官方最大绝对差 | RMS | 输出 SNR | 目标 SI-SDR |
|---|---:|---:|---:|---:|
| main CPU | 6.71e-7 | 6.54e-8 | 123.37 dB | 1.052422 dB |
| main GPU | 1.32e-6 | 9.87e-8 | 119.80 dB | 1.052423 dB |
| split CPU | 6.00e-7 | 3.96e-8 | 125.92 dB | 5.065046 dB |
| split GPU | 1.20e-6 | 7.65e-8 | 120.21 dB | 5.065043 dB |

官方 split 的 SI-SDR 为 5.065047 dB。四个配置均达到本次最大误差 <1e-5、RMS <1e-6 的浮点对齐标准。整段接口内部仍按时间顺序推进，使用相同的状态图。一次传入 252 个原生帧与每次 128 点收发的输出逐点相同。按官方时标去掉首个 256 点延迟并补齐末尾，未做移位搜索。split 在 CPU、GPU 各 6 个后缀扰动点均无受保护前缀变化。稳态首块仍在收满 512 样本时交付，块末前视 ≤384 点、单点 ≤511 点。这里验证的是时序及数值，尚未针对 PyTorch 版本做生产实时性能优化。[CPU 数据](../results/focus_torch_cpu.json) · [GPU 数据](../results/focus_torch_cuda.json)

## 3. 双卡训练与恢复

[样本生成](data.py)保留原例两人用于回归。将 Mini LibriSpeech 剩余的 24 人按编号字符串排序，前 20 人训练，后 4 人验证。每人不同话段分别作注册和目标。生成 380 个训练方向、12 个验证方向，实际只抽样训练 7 步。原料来自 [OpenSLR 31](https://www.openslr.org/31/)，引用与许可见[数据来源](../examples/ATTRIBUTION.md)。

- 单卡 batch 2，全局 batch 4，FP32，每条 32 个 hop 即 512 ms，前 4 帧预热不算损失。随机 SIR 为 −5 至 5 dB，缺席概率 0.2。有效注册特征全部参与反传。采用 AdamW，学习率 1e-5，全局梯度裁剪上限 5。
- 在场时使用相对波形 L1 加 0.5 倍相对幅度谱 L1，缺席时用 10 倍输出均方能量。损失与采样均为本轮自定。训练脚本的目标是确认全链路可微，短裁剪不能替代长语境训练。
- 当前服务器的 NCCL 2.26.2 在两次尝试中未完成初始化。改用单机 Gloo 同步梯度，两张 GPU 各处理本地 batch。未变更现有 CUDA 或 NCCL 环境。每步 592 个参数张量有梯度，第 7 步重新加载后逐张量确认 592 个均有更新。每步抽查 w586，两个副本最大差为 0。日志记录 w602 的注册分支梯度、w434 与 w586 的梯度。第 5 步裁剪前范数达 467.16，正式训练应追查梯度尖峰。
- 分别从第 2、5 步恢复模型与优化器，恢复时相同验证批次的损失与保存前一致。固定验证批次损失依次为 0.726005、0.720410、0.712069、0.707285。首步 10.63 秒，后续约 6.83–7.50 秒/步。rank 0 峰值 PyTorch 已分配显存约 1871 MiB，不代表整卡占用或其他片段长度的需求。[逐步日志](../results/focus_ddp.jsonl)
- 当前每帧调度数百个小算子，cuDNN 提示 GRU 参数需反复整理，双卡训练仍慢。优先尝试按时间批量计算可并行部分，合并 GRU 权重布局，再比较双卡吞吐。固定注册分支可用 --grad-tail 0 停止对注册序列反传，其余正值仅保留最后若干帧的梯度。若要完全复现本次训练，显式使用 185。

| 回归指标 | 转换后未训练 | 第 5 步 | 第 7 步 |
|---|---:|---:|---:|
| 原样例目标 SI-SDR | 5.065 dB | 5.640 dB | 5.855 dB |
| 原样例目标缺席残余电平 | −50.77 dB | −50.12 dB | −49.99 dB |
| 验证 12 方向平均 SI-SDRi | 4.905 dB | 未测 | 5.320 dB |
| 验证 12 方向中位 SI-SDRi | 4.333 dB | 未测 | 4.453 dB |
| 缺席时衰减不足 10 dB | 6/12 | 未测 | 6/12 |

[第 5 步](../results/focus_finetune_5.json) · [第 7 步](../results/focus_finetune_7.json) · [验证集逐条对照](../results/focus_holdout_7.json)。验证集为 6 组混音双向注册，0 dB、3.2 秒，无额外噪声。与验证损失共用 4 位说话人，不是独立盲测集。平均改善受一条增益约 2.82 dB 的样例影响较大，漏声次数没有下降。不能把这 7 步的结果解释为泛化提升或可上线的模型。

## 4. 复跑与继续训练

在仓库根目录执行。已生成样例和缓存的机器可以直接从验证开始。全新环境先按根目录 README 准备原例与语料，安装 `alkove==0.6.1`、NumPy、SoundFile、GPU 版 PyTorch。首次验证加 --fetch 下载官方模型。验证只重建 assets/focus1.pt，微调检查点另存。提交只包含代码和数值，权重、声纹、录音保存在受控目录。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m focus_torch.verify --device cpu --fetch --wav
python -m focus_torch.verify --device cuda --wav
python -m focus_torch.data
python -m unittest -v focus_torch.test_focus

export GLOO_SOCKET_IFNAME=lo
args=(--backend gloo --out assets/demo --batch 2 --hops 32 --warmup 4 --grad-tail 185 --absent 0.2)
torchrun --standalone --nproc-per-node=2 -m focus_torch.train "${args[@]}" --steps 2
torchrun --standalone --nproc-per-node=2 -m focus_torch.train "${args[@]}" --steps 5 --resume assets/demo/step_2.pt
torchrun --standalone --nproc-per-node=2 -m focus_torch.train "${args[@]}" --steps 7 --resume assets/demo/step_5.pt
python -m focus_torch.evaluate assets/demo/step_7.pt
python -m focus_torch.holdout assets/demo/step_7.pt
```

[训练入口](train.py)的 --steps 是累计目标步数。复跑时选新的输出目录，避免混入既有日志。单卡可直接 python -m focus_torch.train 并指定独立目录。正式数据可通过 --train、--valid 指定 JSONL，字段为 speaker、other、target、interferer、enroll 和 voice。路径相对清单，音频为 16 kHz 单声道，voice 为注册录音对应的 192 维 NumPy 向量。训练集与验证集需说话人隔离。当前 [12 方向对照脚本](holdout.py)使用等长样本并一次性打包，仅供本轮小集验证。

```python
import torch
from focus_torch.model import Focus

model = Focus("assets/focus1.pt").cuda().eval()
# 如需加载微调参数，取消以下两行的注释
# state = torch.load("assets/demo/step_7.pt", map_location="cpu", weights_only=True)
# model.load_state_dict(state["model"])
# enroll 为 [B, 80000]，voice 为 [B, 192]，mix 为 [B, samples]，三者均为 CUDA FP32
with torch.no_grad():
    bank = model.sample(enroll)
    output = model.extract(mix, voice, bank)
```

调用 model(frames, voice, bank, state) 可自行传递流状态，输入 [B,T,256]，返回同形状波形和新状态。首帧延迟、最后一帧补零与 8 ms FIFO 使用方法见 [verify.py](verify.py)。
