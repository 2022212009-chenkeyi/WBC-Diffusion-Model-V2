# Experiment C 并行训练准备与预检报告

日期：2026-12-21  
状态：代码和提交脚本已准备；**尚未提交 Slurm 作业，也未启动训练**。

## 1. 检查结论

C1（简短提示）和 C2（视觉定义提示）可以作为两个互相独立的 Slurm 作业提交。当前账户的 `msc` QOS 允许每位用户最多同时运行 2 个作业，最多使用 2 张 A6000；因此两项实验各申请 1 张 A6000 符合当前账户上限。

检查时 `gpu-a6000-1` 上的 10 张卡全部已分配。两个作业可以分别进入队列；它们何时开始取决于资源释放情况。可能先启动一个，另一个继续排队；当两张卡都可用且 CPU、内存满足时，才会同时训练。检查时账户没有其他排队或运行中的 GPU 作业。

集群设置为 `OverSubscribe=NO`，GPU 不会被 Slurm 超额分配；分区 `cluster02` 的最长作业时间为 3 天。脚本为每个作业申请 1 张 A6000、4 CPU、22 GB 内存和 2 天 wall-time。该配置参考了项目既有 A6000 训练任务的申请值。根据 Experiment B 记录的运行速度粗略外推，C 每个训练约数小时；2 天提供了较宽裕的余量，但这只是估算，不是运行保证。

## 2. 代码与脚本

- [C 配置](../../configs/cyto_morphology_conditioned/expC_monocyte_vacuoles.yaml)：固定数据计数、模型 revision、C1/C2 提示词和共同训练参数。
- [提示词构建器](../../scripts/build_expC_prompts.py)：从冻结标签清单为每张图生成 C1/C2 prompt 清单，检查标签、分割数量和 CLIP 77-token 限制。
- [C 训练入口](../../scripts/run_cytodiff_expC_full_wbc.py)：将当前 CytoDiff 数据加载器适配到 WBCAtt+ 五类目录和逐图 prompt；只传入 train/validation。
- [C1 Slurm 脚本](../../jobs/expC1_short_formal.sbatch)：简短形态提示。
- [C2 Slurm 脚本](../../jobs/expC2_visual_formal.sbatch)：视觉定义提示。

训练入口在运行时临时把上游数据加载器的类别表调整为 WBCAtt+ 五类，没有改动 CytoDiff 上游文件，也没有调用 Experiment A/B 的 adapter 或 checkpoint。每个作业从同一个只读 SD2.1 snapshot 独立初始化新的 LoRA。

## 3. 数据与预检

两项训练均使用同一冻结划分和相同训练数据：

| Split | Basophil | Eosinophil | Lymphocyte | Monocyte | Neutrophil | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 739 | 1,871 | 736 | 828 | 1,984 | 6,158 |
| Validation | 124 | 314 | 111 | 146 | 333 | 1,028 |
| Test | 349 | 926 | 367 | 445 | 1,011 | 3,098 |

CPU-only 预检对 C1、C2 分别通过：训练和验证数量及各类数量一致；两套清单样本 ID 和标签相同；非 Monocyte prompt 相同；prompt token 数不超过 77；模型 pin 的 revision 与配置一致；**训练入口不读取测试清单**。测试集仍保留给后续最终评价。预检未加载 GPU，也没有创建训练输出目录。

同一配置固定 seed=2026、512 分辨率、batch size 1、AdamW、学习率 1e-4、cosine scheduler、100 warmup steps、10 epochs（预计 61,580 optimizer updates）、LoRA rank 16、fp16。C1/C2 训练设置相同，区别仅为 Monocyte Vacuoles prompt 文本。两边不会读取对方 checkpoint。

## 4. 并发写入与隔离

输出前缀互不相同：

- C1：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expC1-short/${SLURM_JOB_ID}/`
- C2：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expC2-visual-definition/${SLURM_JOB_ID}/`

每个 job 下再分为 `run/`（训练输入软链接、状态、checkpoint、TensorBoard 输出）和各自的临时缓存目录。`TMPDIR`、`HF_HOME`、`XDG_CACHE_HOME`、`TORCH_HOME`、CUDA kernel cache、Torch extensions、Triton cache 均使用该 job 独有路径。日志使用 `%x-%j` 命名，因此 C1/C2 和不同 job ID 不会互相覆盖。模型 snapshot 只读且强制 Hugging Face 离线模式，不会出现两个作业同时下载或修改同一个模型缓存的情况。

训练入口还会拒绝非空输出目录，避免误覆盖已有结果。两个任务的最终 checkpoint、运行状态和异常记录都写在各自的 `run/` 根目录中。

## 5. 以后由研究者确认后使用的命令

以下命令仅供后续执行，本次没有运行：

```bash
cd /home/keyi005/WBCDiffusion-v2
mkdir -p /projects/keyi005ssd/WBCDiffusion-v2-runs/logs
sbatch jobs/expC1_short_formal.sbatch
sbatch jobs/expC2_visual_formal.sbatch
```

两条 `sbatch` 命令互相独立，没有依赖关系。若资源不足，保持两个 job 在队列中即可；如果希望严格串行，可等 C1 完成后再提交 C2，但这不是当前并行准备方案。

查询状态与资源分配：

```bash
squeue -u "$USER" -o "%.18i %.12j %.8T %.10M %.10l %.6D %R"
sacct -u "$USER" --starttime today --format=JobID,JobName,State,Elapsed,Timelimit,AllocTRES,ExitCode
```

查看实时标准输出/错误日志（将 `<jobid>` 替换为 `sbatch` 返回的编号）：

```bash
tail -f /projects/keyi005ssd/WBCDiffusion-v2-runs/logs/wbc-expC1-short-<jobid>.out
tail -f /projects/keyi005ssd/WBCDiffusion-v2-runs/logs/wbc-expC1-short-<jobid>.err
tail -f /projects/keyi005ssd/WBCDiffusion-v2-runs/logs/wbc-expC2-visual-<jobid>.out
tail -f /projects/keyi005ssd/WBCDiffusion-v2-runs/logs/wbc-expC2-visual-<jobid>.err
```

训练 epoch/验证进度可看各自 `.../<jobid>/run/run_metadata.json` 和 `.../<jobid>/run/cytodiff_output/` 下的训练日志、checkpoint、TensorBoard event 文件。job ID 不同，路径也不同。

## 6. 限制与未执行事项

- 当前 A6000 资源快照显示已满，因此提交后存在排队时间；无法保证 C1/C2 同时立即启动。
- 本报告的资源状态是检查时快照，之后可能变化。
- 本次只做脚本/配置准备和 CPU 预检，未运行 `sbatch`、未分配 GPU、未开始训练、未下载模型、未改变已确认的实验条件。
- 训练结束后的生成、独立 Vacuoles 识别器、图像质量和盲评流程不属于本次 Slurm 并行提交预检，仍须按正式方案后续准备与执行。
