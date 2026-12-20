# Spatiotemporal Conformal Explanations for Video Action Recognition

第一阶段实验记录  /  2026-12-19

## 先看结论

官方验证集标注已核对，500 条视频的候选清单已生成。正式视频到位数为 0，预训练权重未取得。以下结果均属于工程检查，不能用来判断 VideoMAE 的预测保真度或方法优劣。

| 检查 | 输入和模型 | 观察 |
|---|---|---|
| 模型结构与解码 | 雪地犬视频，随机初始化的 86,361,006 参数网络 | 输入 16 × 3 × 224 × 224，归因 8 × 7 × 7。一次前向与求梯度约 0.76 秒，5 次单样本前向平均约 0.29 秒，进程峰值内存约 1.24 GiB |
| CPU 压力测试 | 12 条合成 VP9 视频，随机初始化网络 | 归因、倒放、4 组遮挡与 10 次时段置换合计约 62.3 秒，不含视频生成与解码 |
| 方向对照 | 12 条合成视频，固定方向规则 | 固定画面加动态掩码时，A、B、C、D 组分别有 9、0、0、2 条复现正放和倒放的方向 |
| 校准与评估 | 500 组随机数组和固定非线性分类函数 | 独立执行开发、校准、测试。200 个分数取第 191 个。B 组的模拟测试保留了全部输入，验证指标能识别平凡解 |
| 自动测试 | 12 项 | 全部通过。涵盖嵌套、平分、空权重、最后失败、分位数、掩码展开、倒放、区间及跨卷提取 |

上表使用本机 arm64 CPU、6 个 PyTorch 线程、单条推理。按该单次前向粗估，校准阶段最多 15,200 次遮挡前向约需 74 分钟，另计归因、解码和读写。此为估计值。

## 静态对照为何重要

合成方块分别左移或右移。方向规则统计红通道超过阈值部分的水平位置，按镜像时刻做加权差。把第 8 帧重复 16 次时，正放和倒放的未遮挡分数均为零。再用真实运动序列的掩码覆盖静态画面，某些位置会随时间出现或消失。样例 06 在 A 组的静态遮挡分数为 +0.00183，倒放后为 −0.00183。原运动分数为 +0.23928。仅看首选类别容易忽视这种弱信号。

四组均在固定的 50% 归因权重目标下测试，没有用共形档位。原始运动遮挡后，四组均有 12 条双向一致。D 组随机打乱选中时段后有 109 / 120 次保持正向预测。同一视频的 10 次随机化并非独立样本。正式实验应保留静态对照，特别检查微小分数差和同体积随机对照。上述计数无法说明 D 优于其他方法。

![方向对照](MaskDirectionCheck.png)

## 样本与防泄漏

从 [Qualcomm 官方数据下载页](https://www.qualcomm.com/developer/software/something-something-v-2-dataset/downloads) 的 validation.json 读取 24,777 条标注，逐项交叉核对官方 labels.json 与 [模型配置](https://huggingface.co/MCG-NJU/videomae-base-finetuned-ssv2/tree/main)。模型保持 174 个输出。三对类别为关闭/打开 5/46、右推/左推 93/94、放入/取出 106/148。六类共有 1,577 个候选 ID。按数值 ID 排序后用 Python random.Random(2026) 打乱，取 60/200/240 条。先导 12 条从 60 条开发视频中每类取两条。没有根据预测筛选。

official/split.csv 是暂定清单，official/dev12.csv 是首批子集，official/counts.csv 是各类计数，official/protocol.json 记录输入与清单摘要。官方标注没有提供可直接使用的完整拍摄来源信息，初始 source 为视频 ID。正式校准之前必须做视频内容查重。audit 检查相同字节和缩略灰度序列正反向平均绝对差小于 6 的候选对，该筛查仍可能漏掉同源素材。若发现同源视频，使用 ID 到来源的 JSON 映射重新生成分组清单，并重新运行开发和查重。请勿用校准或测试结果修改候选集。

## 运行方法

在解压目录使用 Python 3.11 或更新版本。若环境已有 PyTorch 和 FFmpeg，可以设置环境变量 FFMPEG 指向可执行文件。否则安装依赖。可用 GPU 时默认使用 CUDA，也可传 --device cpu。

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_action
python diagnostic.py checks
python diagnostic.py checks --stress
python simulate.py checks/simulation.json
python figure.py checks MaskDirectionCheck.png
```

图中文字需要 Hiragino Sans GB 或 Noto Sans CJK SC。提供的 evidence 目录保存本次原始诊断、掩码和日志，重跑默认写入其他目录。diagnostic.py 的 --stress 使用随机参数，只报告计算耗时。simulate.py 只使用随机数组。运行 benchmark.py 输入任意短片路径和输出 JSON 路径可复测尺寸与耗时。

### 正式实验所需文件

遵守数据集研究使用条款和模型许可。在项目目录放置 [MCG-NJU 原始权重](https://huggingface.co/MCG-NJU/videomae-base-finetuned-ssv2/blob/main/pytorch_model.bin) 及按数字 ID 命名的 videos/*.webm。支持子目录。仅先导需要 official/dev12.csv 列出的 12 条。已提供两份模型配置文件，不含视频集和权重。权重 SHA256 应为 b960dafd7b3051e8be4ce7ca1bcbc051012eee2a0767f22dd6b7ca77507b82fb，加载使用 weights_only=True 且严格匹配参数。不会在缺少权重时回退到随机网络。

如果已有官方两个分卷，可按先后顺序流式提取。以下命令中的分卷文件名按实际路径替换。已有视频目录可跳过提取。演练只验证了模拟分卷，尚未验证官方分卷内部布局。

```bash
python extract.py part00.zip part01.zip --manifest official/split.csv --out videos
python experiment.py check
python experiment.py pilot
```

video.py 依照 [Transformers v4.40.0 VideoMAE](https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/models/videomae/modeling_videomae.py) 的参数名独立实现推理。首次接入预训练参数时建议使用 Transformers 4.40.0 对同一输入核对首选类别、logits 和梯度。可在兼容的 Python 3.11 环境执行。此项尚未执行。

```bash
python -m pip install transformers==4.40.0
python verify_reference.py videos/128813.webm
python experiment.py audit
python experiment.py dev
```

查看 runs/audit.json。若出现近重复且经人工复核确认独立，后续命令加 --reviewed-distinct。若需重新分组，使用 python prepare.py 官方标注包.zip config.json 新清单目录 --groups 来源映射.json，随后向每个 experiment.py 命令传入相同的 --split 新清单目录 --out 新运行目录。

完成开发、锁定方法后再执行以下命令。若需要方向评估，提前按视频内容标明每条测试片倒放是否自然，review.json 应包含全部 240 个测试 ID，每个值均为布尔值。未提供 --review 时只做主评估，方向统计的分母为零。

```bash
python experiment.py cal
python experiment.py dev --compare-search
python experiment.py test --review review.json
```

各阶段按视频缓存 JSON 与 NPZ。使用相同参数继续执行即可断点续跑。不同权重、代码、输入、校准或复核条件应使用独立输出目录。输出包含校准轨迹、首个成功档位、最后失败后的档位、翻转率、保留体积、时段数、空间占比、连通块数、单格碎片占比、全片率、正确及错误原预测的保真度、Wilson 区间和 2,000 次按原片配对重采样的体积差区间。逐条耗时包含框架开销。

## 方法与判据

按时间等距取 16 帧，短边缩放至 224 后中心裁剪，使用预处理配置中的 RGB 均值与标准差。遮挡填归一化零值。对原始首选类别计算输入与梯度乘积的绝对值，每 2 帧、32 × 32 像素求和得到 392 块。A 在每段内取块，B 取完整时段，C 全局排序，D 分别按目标权重的平方根取时段和空间块。相同权重按时间和坐标稳定排序。最后一档恢复整个输入。

20 档从 5% 到 100%。视频分数为最后一次失败的档号加一，从未失败时为 1。各方法独立校准，在校准视频与新视频可交换且方法固定的前提下，以 95% 的视频级边际预测一致率为目标。它不保证分类正确或逐类达标。主检验要求 A 和 D 在测试中的预测一致率均达到 95%，且 A 减 D 的平均保留体积至少为 5 个百分点，配对区间下限为正。另列 C 与 D 的差别。若仅有合成结果或方向合格原片不足 30 条，不对真实动作方向能力作总体判断。

## 哪一部分沿用了论文

[Alkhatib 与 Lowry 原论文](https://arxiv.org/pdf/2509.21209) 第 3.1 节式 (3) 用能保持原预测的最高归因阈值评分。paper.py 直接调用课程复现代码 ConformalImageExplainer 的 pixelwise 模式。以一个 2 帧 × 32 × 32 的时空块为一个特征，按时间顺序排成 56 × 7 的指示网格，预测时再展开到 16 帧。这里沿用了选区和评分规则，输入单位已经改为视频。没有把相邻时段的边缘当成空间邻居。

每条校准视频考察第 99 到第 1 百分位的 99 个候选阈值，取可维持原预测者中的最大值。采用课程项目 paper 模式和附录 I 的百分位数做法，跨视频取第 5 百分位。按式 (3) 保留有效零阈值，无可用候选时用负无穷。未使用附录的超像素投票，也不声称插值分位数在非单调预测下与新评分享有相同保证。A 到 D 四组使用累计归因权重和最后一次失败后的档位，均属于研究计划的扩展。P 组和 A 到 D 同用绝对输入乘梯度及同一模型，不涉及 FastSHAP、GradientSHAP 或 KernelSHAP 的视频版。

合成检查用另外 24 条校准样本逐条核对 99 个阈值的独立穷举结果，再用 12 条留出样本核对推理掩码，全部相符。详见 evidence/paper_check.json。该检查与图中 12 条静态对照相互独立。正式 P 组在 A 到 D 完成后复用同一归因、原始预测和数据划分。相同掩码只前向一次，每个校准样本最多另需 99 次前向。输出在 runs/paper 中。

```bash
python paper.py --diagnostic --out checks
python paper.py
```
