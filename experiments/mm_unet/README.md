# MM-UNet 在 FLARE 上的独立横向对比

2026-12-15 · 本机工程准备。未训练 MM-UNet 正式权重，未取得其外部成绩。F-Mean 暂缓。

## 方法与复现范围

参考 [MICCAI 2026 论文](https://papers.miccai.org/miccai-2026/paper/6340_paper.pdf) 第 2 节及[官方代码](https://github.com/bxie9/MM-UNet/tree/30b96a47d342c68074258239a53e8b058558b36c)。作者用混合残差块及双向序列扫描研究三维特征。以官方 bash/id52_training_2026_MMUNet.sh 所指的 AMOS CT Trainer、Dataset052 的 nnUNetPlansResEncM_mamba.json 和实际前向路径为实现依据。引用时标为 MM-UNet（FLARE 同协议适配，自训），不能代替原论文 AMOS 交叉验证结果。

|项目|执行方式|
|---|---|
|官方网络|直接导入 ResidualEncoderUNet_Mamba_B2。六级通道 32/64/128/256/320/320，编码块数 1/3/4/6/6/6，解码每级 1 个块，沿用官方末层归一化初始化|
|双向模块|首级用常规残差块。后五级非降采样同通道块在卷积后进入 LayerNorm 和 BiSSM v2。按原代码展平，反向分支翻转序列，复原后与正向平均再投影，共 20 处|
|依赖差异|官方仓库 mamba 是 gitlink 009bec5，当前快照没有 .gitmodules 映射。官方 bimamba.py 两个可选导入异常路径的解包数量有误。独立 Trainer 加载时仅在内存修正，不改上游文件。用 PyTorch 分组因果卷积及标准 selective_scan_fn 组合替代缺失的融合算子，保留参数、方向和外部投影。CPU 用分块仿射前缀递推。未与作者专用 CUDA 二进制逐元素比对|
|数据与几何|改用 Dataset701_AbdomenCT，50 例训练、50 例外部评价。单 CT 输入、14 通道含背景。官方等距配置改为本项目 3d_fullres 的卷积核和步长，patch 40×224×192，物理 batch 2|
|优化|本项目 nnU-Net Trainer，五级深监督，SGD + Poly，初始学习率 0.01，seed 1234，fold_all 从头训练 1000 轮。不接入 F、C 或额外边界损失|
|推理|checkpoint_best，滑窗 0.5，Gaussian 加权，禁用 TTA，单预处理与单导出进程。运行时副本使用既有低内存逐通道导出。fold_all 的内部伪 Dice 只用于选择权重|
|评分|原网格 13 器官。DSC、NSD 逐对保留四位小数。主动脉、下腔静脉、食管使用既有 GT 轴向范围。双空记 1，单空记 0。表面距离和 BF1 限双方非空，按病例先平均再全体平均。pairs.csv 中比例为 0–1，其余汇总用百分数，距离用 mm|

## 本机验证记录

本机 RTX 3060 Laptop 6 GB，驱动 616.92。现有 stage2_venv 为 Python 3.10.20、torch 2.12.0+cpu、dynamic-network-architectures 0.2、einops 0.8.2。无需改原环境。下列检查只验证实现。

|检查|结果|
|---|---|
|单方向扫描对照逐步递推，137 token 跨块|输出最大绝对差 1.86 × 10⁻⁹，八组输入与参数的梯度最大绝对差 2.38 × 10⁻⁷|
|完整通道与层数，合成输入 2×1×16×32×32|117,613,542 个参数，五级输出空间大小 16×32×32、16×16×16、8×8×8、4×4×4、2×2×2，均 14 通道|
|反向和 SGD|损失 2.640613，已有梯度均有限，20 处正向与 20 处反向 A_log 均有非零梯度|
|原生 Trainer 保存再加载|新建 Trainer，epoch 恢复至 1，抽查首个 SGD 动量一致，推理最大差 0，再优化一步损失 2.629773。合成样本不能衡量收敛|
|评价回归|12 个表面距离参考算例通过。使用历史 C 组 50 例硬预测重算，DSC 87.560338%，NSD 91.355446%，ASSD 1.856229 mm，HD95 12.874035 mm，BF1@1/2/3 为 82.730105%、89.508061%、91.876203%，有效表面对 631。七项均值与原表至少六位小数一致。这是 C 的数据|

本机在 E:/PycharmProjects/MM-Unet/flare 下执行下列 PowerShell 命令。参考 JSON 为原有实验配置，不包含 CT、权重或患者列表。

~~~powershell
$py='E:/PycharmProjects/Hetero-UNet/output/stage2_venv/Scripts/python.exe'
& $py experiments/mm_unet/pipeline.py local --work ../local-check
& $py experiments/mm_unet/test_io.py
~~~

## 服务器交接

单 GPU Linux，沿用已能运行 C 的项目环境，需 PyTorch CUDA、匹配的 mamba_ssm 与 selective_scan_cuda、einops、dynamic-network-architectures、wandb、nibabel、scipy、pandas 及项目 nnU-Net 依赖。禁止把上游 nnUNet 安装到当前环境覆盖本项目。诊断和训练仅加载自有可信检查点，子进程对含 NumPy 日志的原生检查点启用兼容读取。目录示例如下。

~~~bash
cd /hy-tmp
git clone --depth 1 -b codex/mm-unet-flare https://github.com/bianyixiaobai/Hetero-UNet.git flare
git clone https://github.com/bxie9/MM-UNet.git upstream
git -C upstream checkout --detach 30b96a47d342c68074258239a53e8b058558b36c
cd flare
P=experiments/mm_unet/pipeline.py
W=/hy-tmp/mm-flare-run
python "$P" audit --work "$W"
python "$P" cuda --work "$W"
~~~

默认读取 /hy-tmp/data 下的 nnUNet_raw 和 nnUNet_preprocessed。原始数据集需有 labelsTr、imagesVal、labelsVal，预处理需有 nnUNetPlans.json、dataset.json、nnUNetPlans_3d_fullres 下 50 份 npz 和配套 pkl。audit 校验关键配置及 ID，不能替代实际解压和读图。可用 --data 和 --upstream 指定其他位置。

cuda 使用正式尺寸合成数据，核验原生扫描、AMP、梯度、保存恢复、下一步和显存。模型较大，CPU 通过不保证显存够用。若失败先排查，勿单独降低 batch 或 patch。通过后在 tmux 内按顺序运行，或用 all 从 audit 开始串联全部阶段。

~~~bash
set -e
python "$P" train --work "$W"
python "$P" predict --work "$W"
python "$P" score --work "$W"
python "$P" archive --work "$W"
~~~

中断后用 resume 替换 train，读取 checkpoint_latest。已有 final 则跳至 predict。predict 会重算该工作目录的预测，务必专用目录。若更换权重需重跑评价。训练日志在 logs 和 results，预测在 predictions，评分在 scores。archive 打包模型、配置、代码、日志、预测及评分，逐文件回读和 SHA-256 校验，另写整包摘要。预留足够空间供原始产物与 tar 同时存在。归档只保存在服务器本地，未自动上传或关机。正式实验完成后另行备份核验。

## 额外验收

独立副本中，原生 nnUNetPredictor 从临时 checkpoint_best.pth 找到新 Trainer，完成两个重叠窗口的 0.5 步长 Gaussian 推理，输出 14×20×32×32，全部有限。测试仅缩小诊断用 plans。test_io.py 使用模拟文件完成 50 例 ID、配置和归档校验，包括 tar 逐项回读及整包 SHA-256。正式数据须在服务器重跑 audit。实测日志及历史 C 组复算表位于独立仓库外的 ../local-check/logs 和 ../local-check/C-regression。
