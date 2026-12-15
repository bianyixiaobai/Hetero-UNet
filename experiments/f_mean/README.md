# F-Mean 固定等权对照：推理与七项指标评价包

F-Mean 是 F 组的固定等权对照：保留 F 的 12 层 TransMamba、四组分组、五处聚合位置与净残差历史，仅把可学习 Softmax 权重换成常数 α=1/N，无边界头、无边界监督、无边界注入，独立从头训练。回答两个问题：

- **F − F-Mean**：相同历史组织下，学习权重相对固定等权多贡献多少？
- **F-Mean − A**：分组历史复用本身（不依赖学习权重）有什么变化？

设计与本机验证证据见 `Hetero-UNet/docs/stage4/F-Mean_实验设计与本机验证_2026-12-15.md`。

## 文件

| 文件 | 作用 |
|---|---|
| `metric_core.py` | 七项指标表面度量核心，逐字复制自 `output/six_eval_20261214/evaluate.py`（SHA256 见文件头），不得改动 |
| `SurfaceDice.py` | 原样复制自 `Hetero-UNet/evaluation/SurfaceDice.py`（SHA256 2804de9c…） |
| `predict.py` | 外部 50 例推理 + 几何校验 + DSC/NSD 源表，可选装配进 six_eval 式 data 目录 |
| `score.py` | 逐例七项指标评分（DSC/NSD/ASSD/HD95/BF1/BF2/BF3 + 辅助列），行逻辑与归档 evaluate.py 一致 |
| `paired.py` | 病例级配对 bootstrap（20000 次、seed 1234），与归档 analyse.py 同口径 |
| `selftest.py` | 本机回归：重算归档病例并与归档 results 逐字段比对 |

## 本机验证（已通过，2026-12-15）

```powershell
# 单元测试（mam 环境，torch CPU）
$env:PYTHONPATH='E:\PycharmProjects\Hetero-UNet\Hetero-UNet\umamba'
E:\anaconda\envs\mam\python.exe -m unittest nnunetv2.tests.unit_tests.test_mean_residuals -v

# 真实 nnUNet trainer/检查点/predictor 框架检查（隔离 venv，含 nnUNet 依赖）
E:\PycharmProjects\fmean-cpu-venv\Scripts\python.exe Hetero-UNet\scripts\check_fmean_framework.py --output output\fmean_dev_20261215\framework_check

# 评分器回归（与六组补评归档逐字段一致）
E:\PycharmProjects\fmean-cpu-venv\Scripts\python.exe experiments\f_mean\selftest.py

# 配对 bootstrap 回归（F-A / C-F / F-AUX-F 与归档区间 1e-8 一致）
E:\PycharmProjects\fmean-cpu-venv\Scripts\python.exe experiments\f_mean\paired.py --results output\six_eval_20261214\results --volumes output\six_eval_20261214\volumes.csv --out output\fmean_dev_20261215\paired_regression --comparisons F:A C:F F-AUX:F --verify-archive output\six_eval_20261214\tables\paired.csv
```

## 服务器运行步骤（训练完成后）

训练与 F 同协议同入口（run_training 固定 seed 1234，1000 epoch，单卡）：

```bash
nnUNetv2_train 701 3d_fullres all -tr nnUNetTrainerMambaUNetBlockMeanRes
```

推理与评分（在 six_eval 式 data 目录旁组装，GT 与 A/F 等组已就位）：

```bash
cd experiments/f_mean
python predict.py \
  --model-folder $nnUNet_results/Dataset701_AbdomenCT/nnUNetTrainerMambaUNetBlockMeanRes__nnUNetPlans__3d_fullres \
  --images <外部50例 imagesVal> --gt <labelsVal> \
  --eval-code <repo>/Hetero-UNet/evaluation \
  --out /hy-tmp/fmean_eval --data-dir /hy-tmp/fmean_eval/data
python score.py --data /hy-tmp/fmean_eval/data --groups A F F-Mean --out /hy-tmp/fmean_eval/results --workers 8
cp <six_eval归档>/volumes.csv /hy-tmp/fmean_eval/volumes.csv   # 训练标签派生的器官体积分档，原样复用
python paired.py --results /hy-tmp/fmean_eval/results --volumes /hy-tmp/fmean_eval/volumes.csv \
  --out /hy-tmp/fmean_eval/tables --comparisons F:F-Mean F-Mean:A F:A \
  --verify-archive <six_eval归档>/tables/paired.csv
```

`--verify-archive` 会重算 F−A 并要求与归档区间 1e-8 一致，作为整条评分链的在线回归。

## 边界

- 本包不做训练调度、OSS 备份与关机；备份沿用项目既有 verified 流程。
- 临时把已训 F 权重改成等权只能做推理预检，不能替代本对照的独立训练。
- 单种子、无多重校正，按探索性结果解读；区间跨零即"未检出差异"，不得表述为"等效"。
