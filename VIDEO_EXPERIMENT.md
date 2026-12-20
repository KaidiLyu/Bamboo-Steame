# 用短视频测试共形解释区域

## 在这台 Mac 上换视频

解压后保留目录结构。运行 scripts/RunVideo.command 会弹出本地文件选择框。也可以在包根目录执行下面的命令，传入视频路径。脚本使用本机项目的 Python、FFmpeg、ResNet-50 及 FastSHAP 试训权重，按每秒 10 帧处理，输出到新建的 outputs/video_run_… 目录。不会上传视频。建议先试几秒钟的短片，KernelSHAP 花时较长，缓存每帧约 1.5 MB。

```bash
bash scripts/RunVideo.command "/path/to/clip.mp4"
```

正常生成的 input_raw_clean_temporal.mp4 从左到右显示模型看到的输入、逐帧共形、平滑去碎块、加三帧投票后的结果。默认显示 GradientSHAP。若本机存在 Node 和 @napi-rs/canvas，启动器会额外为不超过 1,200 个采样帧的输入生成中文对照视频和结果图。视频只分析视觉信号，输出无声。对照视频将同一序列展示三次，末尾有 5 秒汇总。

## 本次雪地实验

使用本机 iMovie 的 Pets 预览素材 Movie-07.mov、Movie-10.mov。第二段开头 17 帧与第一段末尾重叠。保留第一段前 58 帧，接上第二段全部 45 帧。对合成的 H.264 MP4 以 30000/1001 fps 逐帧分析，总计 103 帧，约 3.44 秒。没有重复抽帧计算指标。演示以每秒 10 帧播放。手机或其他电脑上没有预装此素材时，可以直接换成自己的视频。

原模型只区分 Imagenette 的 10 类。97 帧预测为英国史宾格犬，另外 6 帧为降落伞。这里没有验证犬种，也没有视频动作标签。每帧独立预测，再解释该帧的首选类别。模型输入为 224 × 224 拉伸画面，结果视频按原始长宽比展示掩码。灰色代表归一化后的零值，即训练集 RGB 均值。掩码面积和模型预测用编码前的输入计算。

1. 逐帧共形沿用项目对论文 Scaled Values 的实现。对归因图做逐图标准化，在归一化图片上做 SLIC，目标为 50 个超像素。一个超像素内至少 100 个像素越过阈值时整块入选。
2. 空间清理在排名前做 σ 为 2 像素的高斯平滑。每次评估候选区域都先过滤小于 64 像素的八连通前景，测试也执行同样的步骤。两条流程分别用 48 张独立 Imagenette 校准图、13 个候选百分位点、项目的 paper 分位数规则校准。按固定清理版阈值单独关闭最后的碎块过滤，本片 515 个 Scaled Values 掩码均无变化，说明这一步没有额外去掉任何像素。
3. 额外的三帧投票使用清理后的独立掩码。用迭代 Lucas–Kanade 光流在半分辨率估算当前帧到前后帧的位移，再将两侧掩码映射回当前帧并逐像素取多数。首尾、类别切换、映射越界时回退到当前掩码。投票后再过滤小块。只读相邻帧，不使用上一轮投票结果。这个实验用到后一帧，属于离线后处理，未重新做视频级校准。

基线与清理版使用完全相同的归因张量。GradientSHAP 采样 5 次。KernelSHAP 逐元素共 150,528 个特征，只采样 25 次，每批 4 个扰动，结果对抽样敏感。两者使用种子 2025 加零起始帧号。FastSHAP 为 256 张训练图片得到的试训版，使用 14 × 14 网格。分类器为项目的 ResNet-50。

## 怎么看结果

- sample/summary.csv 记录五种 Scaled Values 解释器和附加的 Pixelwise Saliency 各自的三个版本。sample/per_frame.csv 包含全部 1,854 条逐帧记录。sample/run.json 含类别表、方法顺序、采样时间和统计。CSV 中的帧号从 0 开始，演示画面从 1 开始编号。
- sample/masks.bin 为二进制掩码。按 run.json 的帧、方法、行、列排列。每字节高位在前，使用 np.unpackbits(np.fromfile("sample/masks.bin", dtype=np.uint8)).reshape(103, 18, 224, 224) 读取。sample/input_raw_clean_temporal.mp4 为 GradientSHAP 四联画，按输入视频速度播放。
- matched 和 fidelity 统计遮挡前后类别相同的帧数和比例。empty 与 full 分别统计全灰和保留整帧的情况。保留面积过大也会让一致率很高。KernelSHAP 基线有 64 帧保留全图，9 帧为空，加投票后分别为 1 帧和 0 帧。
- aligned_iou 是在有效光流映射范围内，将前一帧的掩码对齐到当前帧后求交并比，再对帧对取平均。空并集跳过，分母见 aligned_pairs。same_class_iou 只统计原预测相同的相邻帧。投票和该指标共用光流，另提供不使用光流的 unaligned_iou 及绝对面积变化均值 mean_abs_area_change。KernelSHAP 三版平均相邻帧面积变化依次为 30.2、28.6、13.0 个百分点。
- 95% 是原图像校准的目标。103 帧来自一条有时间相关性的样片，不能据此推断新视频的覆盖率或分类准确率。要检验视频级覆盖，需要事先定义每条视频的成功判据，再用互相独立的多条视频分别校准和评估。单条视频内不随机拆邻近帧做校准与测试。

## 其他环境和复现

压缩包未分发模型权重或原始素材。脚本可放回项目根目录，或从项目提供两个可信的本地权重路径。configs/video_48.json 内含本次校准分数、归一化参数和权重校验值。更换模型需重新校准。核心脚本依赖 Python 3.10 或以上版本、NumPy、SciPy、scikit-image、torch、torchvision、captum、scikit-learn 和 FFmpeg。FFmpeg 可以通过环境变量 FFMPEG、系统 PATH 或 imageio-ffmpeg 提供。演示渲染需 Node、@napi-rs/canvas 和中文字体。启动器针对本机目录布局，其他电脑建议用以下命令。

```bash
python scripts/run_video_experiment.py input.mp4 --output outputs/video_new --fps 10 \
  --checkpoint outputs/imagenette_resnet50_stretch/best.pt \
  --fastshap outputs/cleanup_explainer_retrained/best.pt

node scripts/render_video_demo.cjs input.mp4 outputs/video_new outputs/video_new
PYTHONPATH=src python -m unittest discover -s tests -v
```

仅运行 GradientSHAP 可加 --methods GradientSHAP，不需要 FastSHAP 权重。只测试前 30 个采样帧可加 --limit 30。此时使用四联画视频即可，中文演示需要完整五种方法。复跑同一输入和参数可以复用已完成的特征块，改变视频或参数请使用新输出目录。脚本对所有采样帧做分析，不自动识别切镜，跨镜头的光流可能不可靠。

如需在已安装示例素材的 Mac 上重建本次输入，可在包根目录用下面的命令。复现时将上述 --fps 改为 30000/1001。本机 FFmpeg 为 7.1，不同版本重新编码可能影响像素及预测。

```bash
src=/Applications/iMovie.app/Contents/Resources/Trailers/PreviewMovies/Pets
ffmpeg -i "$src/Movie-07.mov" -i "$src/Movie-10.mov" \
  -filter_complex "[0:v]trim=end_frame=58,setpts=PTS-STARTPTS[a];[1:v]setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0,fps=30000/1001[v]" \
  -map '[v]' -an -c:v libx264 -crf 12 -pix_fmt yuv420p -movflags +faststart SnowDog.mp4
```
