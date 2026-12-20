# KernelSHAP：学校 NVIDIA GPU 运行说明

这份指南对应团队仓库的 Imagenette 实验，不是论文作者的原始实现。先确认学校机器的系统、GPU、驱动、存储与作业规则；以下命令用于 Linux bash。若学校使用 Windows、容器或 Slurm，需要相应调整，不要在共享登录节点运行完整计算。

## 1. 实验内容与现有状态

- 使用已发布的 ResNet-50 `best.pt`、Imagenette 320px、仓库内固定划分和预处理。校准 2,924 张、测试 1,001 张。
- KernelSHAP 使用 Captum，特征为 RGB 单个元素，每张图采样 25 个组合，零基线，解释原图预测类别，RGB 分数相加。该设置沿用团队的参考设置，采样少于特征数，属于欠定近似；不能把相近的数值视为解释稳定或论文完全复现。
- `smoke` 为 8 张校准及 8 张测试样本，用于检查流程；`full` 才是完整数据实验。小样本的指标不是论文实验结果。
- 已有参考表在 `outputs/imagenette_results_stretch/`；重新运行生成的表写到单独目录，不能冒充历史结果或论文结果。

## 2. 文件与环境

把准备好的项目压缩包传到学校许可的存储位置并解压，进入项目根目录。检查 `outputs/imagenette_resnet50_stretch/best.pt` 存在。代码和模型是私有团队项目，传输前遵守团队与学校的访问规则。

使用学校提供的 Python（项目要求 3.10+；团队验证记录使用 3.13）和兼容 GPU 驱动的 CUDA 版本。下面的安装命令来自团队验证环境，是否适合学校 GPU 要先确认：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[torch,explainers]'
python -m pip check
python -c 'import torch; print("torch:", torch.__version__, "CUDA:", torch.version.cuda, "GPU available:", torch.cuda.is_available()); assert torch.cuda.is_available()'
```

如果 CUDA 不可用，先检查是否处在 GPU 计算节点、驱动和学校指定的模块，不要把错误的环境用于正式结果。团队并未锁定所有依赖，实验应保存运行版本。

## 3. 数据集

如果学校环境允许下载，下面的命令会在项目的 `data/` 下下载 Imagenette 320px。也可以提前下载，再按学校规定传过去。需要足够空间；网络访问和下载时间取决于学校环境。

```bash
python -c "from torchvision.datasets import Imagenette; Imagenette('data', split='train', size='320px', download=True)"
```

如果已将下载好的 `imagenette2-320.tgz` 带到学校，进入项目根目录后使用以下命令（将 `/path/to/` 换成文件实际位置）：

```bash
mkdir -p data
tar -xzf /path/to/imagenette2-320.tgz -C data
```

保留 `outputs/imagenette_split.json`，不要重新随机划分数据。若数据在其他目录，运行时传入 `--data-root /path/to/data`，该目录下应有 `imagenette2-320`。

## 4. 预约后的快速检查

先执行以下检查。它会核对模型、数据集、划分、GPU 和 GPU 是否支持脚本所用的 bfloat16，并显示可用显存和存储空间；这不代表后续运行一定成功。

```bash
python scripts/run_kernelshap_gpu.py --preflight-only --data-root data
```

检查通过后再运行小样本：

```bash
python scripts/run_kernelshap_gpu.py --mode smoke --data-root data
```

该命令检查 GPU、模型与数据后，依次生成数据和预测缓存、SLIC 分割、KernelSHAP 解释及 95% 置信水平下的四种评估。默认每批 4 张图片、每次最多处理 4 个遮挡样本；若 GPU 内存不足，可以减小 `--batch-size` 和 `--perturbations-per-eval`，分别提供正整数。输出写入 `outputs/kernelshap_smoke_*_recomputed/`。请保留这些输出和日志，并据此估计完整任务时长；单图耗时乘以 3,925 仅能粗略估计 KernelSHAP 阶段，不包括其他步骤、排队及硬件波动。

如果这些目录已经存在，必须先核对旧运行的环境与参数；不同设备或参数不能共用缓存。不要把本机 CPU 小样本目录带入 GPU 实验。

## 5. 正式实验

小样本通过且已分配足够 GPU 时间后，使用学校认可的作业提交方式运行：

```bash
python scripts/run_kernelshap_gpu.py --mode full --data-root data
```

流程会分别评估 85%、90%、95%、99% 和四种 conformity 方法。完整 KernelSHAP 可能需要数小时甚至更久，时间取决于硬件；请先测试学校 GPU 的速度和内存。图片、解释以及校准结果分阶段保存；校准按 16 张图片分段写入，单段中断时该段可能需要重算。恢复时必须保留相同的工作目录，并使用同一套模型、数据、代码、参数和软件环境，避免混用缓存。脚本记录模型、代码、划分的 SHA256、设备、版本与实验参数；当记录的环境变化时会要求先保留或重命名旧输出。请事先确认学校的预约结束后数据是否保留；如果清理工作目录，断点恢复也会失效。

结果位于 `outputs/kernelshap_full_results_recomputed/results.csv` 和 `results.json`。保留 `run_environment.json`、运行日志和完整配置，再与 `outputs/imagenette_results_stretch/paper_comparison_0.95.csv` 比较。汇报时说明模型、数据划分、样本数、预处理、采样设置、计算环境和与论文的差异，不保证数值完全一致。
