# 五种图像解释器的区域清理实验

这次只改解释区域。分类器和填充值保持不变。每个候选区域都先清理，再送入原 ResNet-50 判断是否保留原预测。原始组和清理组各自校准，测试时沿用对应规则。原评估入口默认关闭这两项处理。

## 结果怎么读

本轮使用固定 Imagenette 划分中前 48 张校准图和前 48 张测试图，覆盖所有 10 个类别。目标为 95%。Fidelity 统计遮挡前后首选类别相同的比例。每多对一张，比例就增加约 2.08 个百分点。

- 全部 960 个清理后掩码都没有小于 64 像素的前景连通块。20 组中 13 组的平均连通块数下降，1 组持平，6 组增加。面积阈值只限制每个块的大小，重新校准后，总块数仍可能增加。
- 预测一致张数在 5 组上升、11 组不变、4 组下降。保留面积在 10 组缩小、10 组扩大。适合按解释器和方法分别判断。
- 优先关注 Saliency 的 Summed。预测一致仍为 46/48，平均面积从 94.14% 降至 81.62%，连通块从 80.71 个降至 3.33 个。KernelSHAP 的 Pixelwise 从 42/48 升到 44/48，但保留面积从 83.59% 增到 90.23%。
- FastSHAP 在项目中从 14×14 网格上采样，每格覆盖 16×16 像素。原始 Pixelwise 本来就没有低于 64 像素的连通块。本次试训版在清理后平均块数从 9.40 增到 10.08。
- 有两组清理后各出现 1 张空掩码，分别是 GradientSHAP 和 KernelSHAP 的 Superpixel。空掩码仍计入分母。表里的 nonempty_match 只给非空且预测一致的图记一次成功。

同一批图同时用于多项探索，结果只适合选下一步实验方案。候选区域增大时，预测可能反复改变，95% 是校准目标。数据没有验证语义边界或因果关系。

## 算法与代码

1. 五种解释器的归因图先按原规则合并通道。清理组在图内使用标准差 2 像素的高斯平滑，随后才做排序、分位点筛选或标准化。输入图像和掩码外的训练集均值填充保持原样。
2. 每个候选掩码生成后，按八连通标记前景。面积小于 64 像素的块清零，恰好 64 像素的块保留。可保留多个分离的大区域。空掩码如实记录。
3. Pixelwise、Superpixel、Scaled 和 Summed 在校准和推理中都调用同一过滤函数。保留了仓库已有的 Summed 评分和带符号累积规则。没有满足条件的候选时，记录无穷分数，避免分位数插值产生 NaN。
4. 核心改动在 src/conformal_explainer/regions.py 与 core.py。比较入口是 scripts/run_region_cleanup.py。传入 --smooth-sigma 0 可单独测试去碎块，需选择新的结果目录。输出目录按输入指纹和处理方式隔离分块分数。
5. 试验采用项目原有 paper 分位数规则，--quick 使用 99、95、90、80、70、60、50、40、30、20、10、5、1 共 13 个候选分位点。去掉 --quick 恢复 99 个候选。没有与团队全量历史表混算。

## 模型来源与复现

同一个 stretch ResNet-50 用于所有遮挡评估。KernelSHAP 沿用 25 次采样，每批 4 次扰动，元素级归因。该采样量远小于特征数。代码直接重排逐元素系数，已与旧缓存中的 16 张归因图逐元素核对。GradientSHAP 使用 5 次采样。Saliency 和 Input×Gradient 使用原项目的梯度实现。

**FastSHAP 是试训版。** 本地缺少原团队的解释器权重。沿用项目的代理网络和截断 ResNet-50，用原分类器参数初始化可复用层。固定训练集前 256 张、验证集前 48 张，代理网络训练 3 轮，解释器训练 4 轮，分别按验证损失选择权重。校准和测试图片不参与训练。不能据此比较原版 FastSHAP 与其他解释器的排名。

已有五份标准归因缓存时，从项目根目录运行以下命令。使用仓库的 Python 环境和可信的本地模型权重。

```bash
python scripts/run_region_cleanup.py --cache-dir outputs/imagenette_cache_stretch_recomputed --device cuda --output-dir outputs/cleanup_full_recomputed
```

从头复现 CPU 小样本时，先按项目 README 准备依赖、权重和含 imagenette2-320 的 data 目录。已有本轮缓存可从第二条命令运行。完整分类器和训练集不在补丁包内。

```bash
bash scripts/prepare_cleanup_pilot.sh data
python scripts/run_region_cleanup.py --cache-dir outputs/cleanup_cache_recomputed --output-dir outputs/cleanup_pilot_recomputed --fastshap fastshap_pilot --device cpu --batch-size 8 --quick
python scripts/export_cleanup_report.py --cache-dir outputs/cleanup_cache_recomputed --output-dir outputs/cleanup_pilot_recomputed
PYTHONPATH=src python -m unittest discover -s tests -v
```

## 输出

- RegionCleanup.html 可用支持 DecompressionStream 的现代浏览器离线打开。可切换 4 种区域方法、48 张测试图，横看 5 个解释器，纵看清理前后。白色为保留区域。
- results.csv 每行是一种配置。area 是保留面积比例，components 和 small_components 是平均连通块数与小碎块数，edge_change 是水平或垂直相邻像素中掩码取值不同的比例，failed_search 是没有成功候选的校准图数量。
- per_image.csv 可用 explainer、method、test_index 对齐原始和清理结果。test_index 从零开始，对应项目划分中的 test_indices。
- protocol.json 记录设备、参数、版本和缓存指纹。重新运行时会先核对输入，逐块恢复校准分数，再计算测试指标。
