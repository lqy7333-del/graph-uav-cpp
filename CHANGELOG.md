## 2026-12-17

### S3 formal scale-extension results (30 fields)

- 30/30 GA searches completed, all wall-limited after mean196.77 evaluations
  (98–251), mean2.63 outer rounds; 150 controls and 180 trajectory replays complete.
- 30-field primary: GA T_extra6568.23 s vs A10 u1060 6395.10 s; saving173.14 s
  (2.636%), 95% CI[109.35,237.64], p=0.0001, Holm0.0002, 26/30 CHANet wins.
- Absolute advantage grows 10→30 but relative improvement is2.982% at20 and2.636% at30.
  A30 u1060 beats A10 u1060 by147.01 s (p=0.0004, 23/30); A30 u1200 by42.78 s
  (p=0.2305). 40-field candidates0/100; no40 formal results.
- GA budget:30-field wall rate100%, mean evaluations down47.8% and outer rounds
  down54.1% versus20. At common evaluation98, GA total-time disadvantage remains
  +226.79 s at30. Primary, auxiliary, cost/return, budget and A30 tables, figures,
  full trace results, GA histories/actions, README and tests added.

### S3 scale-extension formal freeze (30 fields; 40 blocked by geometry)

- Seed audit rejected 2,300,000 (S2 overlap), chose 30-field block 2,500,000 and
  the conflict-free 40-field suggested block 2,400,000.
- 30-field panel frozen: 30 accepted of 31 candidates; seed 2,500,005 rejected for
  polygon overlap; 30 snapshots/manifest/config/SHA256 saved.
- 40-field precheck: 0/100 generated; all failed the unmodified 40-field tessellated
  workspace with expected geometry placement errors. 40-field panel, smoke, controls
  and GA queue are paused; no workspace/area/algorithm change.
- Added GA observation-only logging (candidate wall, best-so-far, refresh action
  traces), integrity-validating resumable queue, four-CHANet sequential controls,
  independent 5-evaluation 30-field smoke, tests and protocol. 30-field smoke
  completed all six methods/replays; tests: 4 S3 + 87 relevant historical passed.

## 2026-12-16

### S2 compact-scene lightweight validation

- Replayed 12 stored S2 traces (6 20-field maps x GA/CHANet) with zero errors and
  closed A/B ledgers (max distance 3.6e-11 m; A/B extra 1.8e-12 s).
- G1 generated with 91/500 geometry-valid candidates; three matched pairs frozen
  before solver runs under equal 55-evaluation GA budgets (330 evaluations) and six
  u1060 greedy episodes.
- Mean T_extra saving fell 136.8 -> 78.6 s; 0/3 pairs expanded; mean relative
  improvement 3.55% -> 1.69% (-1.86 pp). G1 CHANet still better on average, 2/3.
- The new scene amplified return and exit-connector advantages but amplified the
  complete inter-field disadvantage more; G1 was not uniformly more compact/closer
  than matched G0.
- Disclosed implementation history: one 240 s/47-evaluation aborted first attempt
  and one wrong-snapshot invalid G1 run; both archived and excluded from six valid
  formal rows. New S2 scripts, geometry, plots, CSV/JSON and tests included.

### S1 formal trajectory mechanism analysis

- Replayed 360 stored traces (90 formal 10/15/20-field instances × GA final/initializer,
  CHANet u1060/u1200); zero missing actions, zero regenerated, max cost error 0.0 s.
- Added two closed ledgers (field/internal-external and complete between-spray paths);
  max distance closure 4.4e-11 m and time closure 2.7e-12 s.
- Formal results: GA still uses same-boundary 70.3/89.0/86.4% vs CHANet
  48.4/48.7/54.5% under free choice; CHANet exit-connector saving
  23.9/44.3/91.1 s; complete between-field time is worse for CHANet
  (−20.4/−53.2/−60.9 s); net T_extra −7.9/+37.2/+119.1 s.
- All visits have both exit types feasible; no forced-choice visits.
- GA initialization is 100% same-boundary; reduction after search remains partial;
  per-action fallback source is not stored (only aggregate fallback counts).
- Added six S1 tests (passed) and report/figures/CSV/JSON under
  `docs/solver_mechanism_s1/`.

## 2026-11-11

### 139. **Framework formal-area acceptance blocked by D→P error**

- Test-only cross-platform float tolerance fix (61 passed); no algorithm change.
- 3 formal-area acceptance instances 1,900,400–1,900,402; CC search completed.
- D→P failed with `ValueError: Planned strokes do not cover assigned grid points`
  on instance 1900400; P→D not started; no acceptance receipt.
- Formal 10/20 queue stopped and not started; diagnostics preserved.

### 路径生成框架第四至六段：P→D、联合验收与共同面板工具

- 实现访问/份额驱动的 P→D、有界区域修复及共享执行重放，候选划分开销计入在线预算。
- 新增可信快照 manifest、三框架队列、身份校验恢复、失败保留、分项/配对统计与审计作图。
- 正式入口要求相同代码/物理配置且独立的正式面积验收凭证；小面积 smoke 不可放行正式搜索。
- 98 项相关回归通过；三张小面积 10 地块地图共 9 次搜索完成并重放一致。
- 正式面积验收与 10/20 地块共同面板搜索尚未运行；详见阶段 4–6 交付说明。

### 路径生成框架第三段：D→P 固定分区与嵌套 GA

- 新增资源可行预划分、不可变子任务排列及门 key 搜索，复用既有 inner GA 与第二段共享执行器。
- 预处理计入墙钟；记录分区探测、失败、quota、候选及完整可重放 incumbent，无 CC fallback。
- 现有 GA CLI 新增 --framework divide_then_plan，默认 CC 不变。
- 相关测试 50 passed；小面积新 10 地块 smoke 完成 5 次评估及重放，无性能结论。
- 未正式搜索或训练；第四段 P→D 待实现。

### 路径生成框架第二段：共享区域规划、执行与重放

- 拆分 CC 规划/执行，新增显式 RegionTask 路径入口与版本化 CoveragePlan。
- 共享物理补给、覆盖结算和时间账本；新增过期规划拒绝、返航资源预检和原子回滚。
- 固定区域允许显式补给后执行，不重分区；完整几何 trace 可从初始快照独立重放。
- 改动前 CC 完整轨迹 oracle 保持一致；新区域执行测试 19 项，相关回归共 107 passed。
- 未训练、未搜索、未运行 GPU 或正式面板；交接见 docs/framework_baseline_stage2_review.md。

### 路径生成框架基线：六段计划与第一段接口契约

- 基于 af12bca 建立独立分支；记录六段实施计划、D→P/P→D 开发协议及共享执行接口审查。
- 新增纯数据 RegionTask、离散分区完整性校验及覆盖份额归一化；尚未接入生产执行。
- 明确现有执行器的区域重生成、CC 专属补给触发与事务回滚边界，留待第二段处理。
- 契约、现有 GA、配置执行器相关测试 30 passed；未运行训练、正式搜索或 GPU 测试。
- 交接见 docs/framework_baseline_plan.md、framework_baseline_protocol.md、framework_baseline_stage1_review.md。

## 2026-11-10

### 137. **独立 10 地块 nested-GA seed42 对照评估完成**

- 30 个全新冻结实例（1,500,000–1,500,029），每实例只跑 search seed42；
  seed43/44 旧结果移入 historical 目录，不进入统计。
- 方法：“嵌套GA，每次最多385次候选评估或1800秒搜索时间，先到者停止。”
- 任务完成 30/30；计划搜索完成 23/30；wall-limit 7/30，均保留完整 incumbent。
- GA 均值 3231.8 s；NN 3320.0、GA init 3344.8、A10 u1060 3230.0、
  A10 u1200 3222.6。
- 主比较：NN−GA **+88.2 s** [54.8,121.1]，GA 胜24/30，Holm p=0.0004；
  GA−A10 u1060 **+1.73 s** [−29.1,34.3]，胜14/负16，Holm p=0.918，
  near-parity、不能宣称优势或等效。
- 搜索：评估均值361.8（184–385），outer均值5.5（2–6），计划搜索完成23/30；
  fallback均值23.75%，search均值1140s，总search wall 9.5h；逐实例动作已重放。
- 单搜索seed、单RL训练seed；未 sealed、未20/30、未调参。

### 136. **独立 nested-GA 队列修订（方案1）**

（历史修订；后续已由 137 的单 seed42 预算取代。）

- 首次3连wall-limit后暂停检查完成；修订为后续wall-limit正常记录、不暂停，
  非有限值/账本/重放/程序异常仍停止。
- 已完成6/90保留不重跑；1500001三次wall-limited作为正式结果纳入。
- 剩余84次搜索预算上限约42h搜索墙钟；不设18–24h总cap，不压缩实验。
- 方法描述固定为“嵌套GA，每次最多385次候选评估或1800秒搜索时间，先到者停止”。
- 30个实例、90次搜索全部纳入统计；区分任务完成、计划搜索完成和停止原因。
- 同快照 controls 已先行完成：NN/GA初始化/A10 u1060/A10 u1200。

### 135. **Nested-GA 记录修复与多代修正 pilot**

- 修复 GA 过程记录：保存部分 inner quota、generation/candidate、outer 轮次与
  fallback 来源（初始化/序列耗尽/跳过槽位），不改变搜索规则；测试 34 passed。
- 同一 5 个快照重跑 corrected pilot：outer population4 × 6 scored rounds，
  inner8×2，385 evaluations/search；5/5 搜索均完成 6 轮、24 个 full quota，
  未触发1200s安全墙。
- corrected GA 均值 3085.2 s；对 NN +86.1 s（5/5）、GA init +70.0 s（5/5）、
  A10 u1060 −99.8 s（1/5）、A10 u1200 −23.2 s（3/5）。
- 刷新口径修正：5 次运行共 **24** 次 incumbent 刷新 = 5 次初始化（每次1次）
  + 19 次搜索改进；先前“22/仅1次初始化”是报告错误。旧 pilot 的 partial quota
  缺失仍保留为审计问题，修正版外层预算中断问题已解决。
- 旧 8×4 pilot 保留为开发记录并加注：其预算不足、partial quota 未被记录；
  不用它作“充分双层进化”结论。未训练RL、未跑20/30、未跑sealed test。

### 134. **Nested-GA 10 地块、5 实例、3 搜索 seed pilot**

- 验收 `136074e`：指定测试 33 passed；新增同快照对照适配测试 1 passed；
  独立 smoke（seed1400100，5 evals）完成、返航、重放和时间账本闭合。
- 开发面板 seeds 1,400,000–1,400,004；15 次有界搜索全部完成。
  300 s wall cap 全部触发；候选评估 108–243/500，inner quota 全为完整16；
  fallback 步数平均 20.2%（一次100%），14/15 搜索较初始化有改进。
- 同快照对照（baseline−GA，正值 GA 更快）：NN +62.7 s（5/5）、GA init
  +46.5 s（5/5）；A10 u1060 −123.2 s（仅1/5）、A10 u1200 −46.7 s（仅1/5）。
  GA best-of-3 3077.0 s（三倍预算）仍未稳定超过 A10 best。
- 明确记录 wall cap 绑定、评估预算未用满与 fallback 混杂；未在事后调参，
  未运行20/30地块、未训练RL、未运行sealed test。
- 报告、原始搜索记录、同快照对照、进展曲线、manifest 和环境版本已归档。

### 126. Independent nested-GA baseline

- Outer repeated field-visit sequence, inner feasible gate random-key GA; same
  environment action mask, workload estimation and full time ledger as RL.
- Equal inner quotas, bounded evaluation/wall budgets, global complete incumbent,
  exact action replay and persistent instance snapshots; no learned initialization.
- Action-space nearest initializer explicitly distinct from legacy NN.
- Added runner and correctness tests; protocol in docs/nested_ga_protocol.md.
- No training or full pilot executed by this change.
## 2026-11-06

### 125. **CHANet 组件消融 C/D：去跨地块/去内部边界交互**

- 新增 `no_cross_field_boundary`（C）和 `no_intra_boundary`（D）variant；
  NodeLocalResidual 以逐节点残差 MLP 替换对应 BoundaryInter/Intra 层，保持
  residual/LayerNorm/GELU，宽度902按参数量规则选择。
- C/D encoder 983,174 vs A 983,296（−122，−0.0124%）；actor 1,252,105 vs
  1,252,227；替换层 232,198 vs 232,320。
- 配对初始化扩展为复制所有未替换模块，包括保留的图交互层；仅替换层随机初始化；
  optimizer 新建；strict load。
- C/D 四卡 smoke、update3→4 恢复均通过；12 episodes/rank、seed/指纹与 A 一致、
  无门禁/NaN/DDP 错误。
- 新增 C/D edge-isolation、local isolation、single/batch、paired-init 测试；
  targeted tests 50 passed。
- C/D 正式 1,200-update 训练已按顺序启动，结果待汇总。

### 124. **CHANet A/B 在全新 10 地块实例上的配对确认**

- 冻结 A_u1060、A_u1200、B_u760、B_u1200，在 20 个全新 10 地块实例上
  与 NN 配对评估；所有模型 20/20 完成。
- 验证最佳差距保留并扩大：B_u760−A_u1060 = **+118.03 s** [64.24,170.07]，
  A 17/20；final 差距 B_u1200−A_u1200 = **+136.71 s** [104.78,169.66]，
  A 19/20。正值表示 A 更好。
- A_u1200 在该 fresh panel 上比 A_u1060 快 44.49 s；B_u1200 与 B_u760
  的差值 −25.82 s 区间跨 0。未据 fresh panel 重选模型。
- B 的劣势仍主要来自 nonwork；work base 基本相同。
- 这是单配对种子的 20 实例确认面板，不是 sealed test，不增加训练种子/预算。

### 123. **CHANet 主消融 B/node_mlp seed42 完成**

- A 复用 `formal_random_instances_s42`；B 从 A update0 配对初始化，`node_mlp`
  去除消息传递/边属性；B encoder 982,630 params vs A 983,296。
- B 4-GPU smoke、update3→4 恢复、1,200-update 正式训练均通过；无失败/截断/NaN/门禁失败。
- 固定验证面板：A best u1060 3280.0 s，B best u760 3383.6 s；B−A +103.61 s
  [63.25,142.93]，A 24/30。A u1200 3314.3 vs B 3397.3，B−A +82.96 s
  [47.12,117.53]，A 24/30。
- 诊断面板（仅观察）：A best u1180 3374.9，B best u760 3468.0；不用于选模型。
- 差异主要是 nonwork：selected B−A work +0.4 s、nonwork +86.7 s、maneuver +16.6 s。
- A wall 9h23m40s，B 8h40m57s；两臂各 19,200 episodes，0 failures/truncations。
- 单配对训练 seed；未运行 sealed test，不增加种子/预算。

### 124. CHANet 主消融：配对随机初始化的逐节点 MLP 基线

- 新增 `rl.encoder.variant=node_mlp`，默认 `chanet` 行为保持不变。
  单节点 MLP 保留 UAV 状态条件，不读取图边/边属性；保留全局汇聚和原动作解码器。
- 单图与批量编码统一支持 B；默认编码器参数 A=983,296、B=982,630，差约0.07%。
- 新增 `--paired-init`，只接受 A update0；复制公共模块及 critic 的初始随机权重，
  新建 optimizer，不加载已训练权重。校验配置、面板和实例流配对，保存来源哈希。
- checkpoint 记录并恢复 encoder variant 和配对来源；增加 `--stop-at` 支持保持
  1,200-update 时间表的有界 smoke。正式训练入口和启动步骤见消融协议。
- 新增消融集成测试，已有45项相关回归通过；本地不启动正式训练，GPU smoke交工作站。

## 2026-11-02

### 122. **正式预算改为 1,200 updates：600 只作中期检查**

- 随机 10 地块训练预算从 600 改为 **1,200 updates / 19,200 episodes**；600 是中期
  检查点，不是可随意改预算的边界。
- 每 10 updates 保存 checkpoint；每 **20** updates 做完整诊断/验证面板评估，
  update 0 也评估；1,200 轮共 61 个评估点，与原 600/10 方案次数相同。
- 熵退火按 1,200 总预算在启动前冻结；不在 600 后改预算或重解释时间表。
- 评估仍约 2.5–3 h；训练按随机实例 smoke 外推约 9.3 h；总预算约 12–13 h。
- 新增 eval 频率测试；正式 1,200-update 训练仍未启动。

### 122. **随机实例正式训练前修复：恢复选模、参数边界与生成错误**

- 换目录恢复按 checkpoint 截止节点复制评估历史，重建诊断/验证 best 和曲线，
  同时复制历史最佳 checkpoint；恢复后的评估也从完整历史重算 best。
  同目录从旧节点回退且存在更晚评估时拒绝，避免混入未来结果。
- 命令行训练参数用未指定状态区分默认与显式覆盖：恢复时未指定则继承，
  显式不一致则拒绝；不再先覆盖 seed/budget 再校验。
- 恢复后不覆盖 resolved config，检查实际 actor/critic optimizer LR 与配置一致；
  保留原始初始化权重哈希，恢复配置记录不覆盖原始启动记录。
- 新增 GeometryGenerationError，仅几何生成失败允许重试；普通 RuntimeError、
  配置/字段错误直接交给失败处理。重试 seed、次数和异常原因链立即写入每 rank JSONL。
- 恢复历史准备失败走 all-rank phase check；未改 PPO、reward、网络或正式预算。
- 新增 11 项回归用例，包含实际 CPU 连续 2-update 与 1→2 换目录恢复：
  actor/critic 逐位一致、实例流一致、最佳记录一致、实际 LR 一致。
- 共 58 项相关测试通过（新增 11、随机实例/完整轨迹 17、生成器/固定实例 30）；
  三处历史几何故障注入同步改用专用异常。本地未运行 CUDA/NCCL，未启动正式训练。

### 121. **随机 10 地块实例训练协议：每次 episode 生成新地图**

- 撤回“固定十训练实例拟合”目标；正式训练改为固定 **10 地块规模**、每条训练
  episode 重新生成实例；原 `train10` 改为固定诊断面板，`valid30` 为固定验证面板。
- 新增 `RandomInstanceEpisodeTrainer` / `episode_random_worker.py`：每 rank 独立
  seed 流，seed 为 `base + rank*1,000,000 + counter*64 + attempt`，与动作长度/
  策略 RNG/评估隔离；生成重试有上限并逐 episode 记录。
- 每 rank 4 条完整 episode、4 卡 16 条；保留 GAE/PPO、mask/padding、全局
  mini-batch 归一化、门禁、动作重放和失败保留。
- checkpoint 保存 instance stream、生成配置哈希、面板哈希、mode/fields/
  world/budget/episodes/seed/max steps；边界恢复验证后续 seed/指纹一致。
- 4-GPU random-init 3-update smoke：148 s wall、83.9 s 训练、48 episodes、
  954 transitions、24 同步步；4 rank 各 12 个不同 seed/指纹，全部 10 地块。
- 新测试 5 项；完整套件 309 项中 307 通过，2 项为 baseline 已有失败。
- 正式 600-update / 9,600 episodes 训练未启动。

### 120. **真实 DDP 故障注入验收：Gloo 双 rank 与 NCCL 4 卡**

- actor/critic 使用 DistributedDataParallel；生产 EpisodeRolloutTrainer 在
  rank1 首次 DDP policy forward 之后注入采样异常，rank0 正常继续。
- 2-rank Gloo 与 4-GPU NCCL 采样故障：所有 rank 受限退出，update_count=0，
  无 train_log，run_failures 诊断写入。
- 相同 DDP 包装下注入 gate 构造异常：所有 rank 退出、无 optimizer 更新、诊断写入。
- 两 rank 不等长梯度与集中参考：actor 5.96e-08，critic 2.98e-08。
- 评估失败按完成状态/终止原因/成本比较；同目录恢复、max step 和验证 bank 校验通过。
- 完整套件 304 项中 302 通过，2 项为 baseline 911da56 已有失败。
- 正式 600-update 随机初始化训练仍未启动。

### 118. **完整 episode PPO 审查修复：mini-batch 归一化、全局 padding 跳过、故障同步、恢复校验**

- `update_masked` 按当前同步 mini-batch 的全局有效样本数归一化，而不是整份
  rollout 长度；恢复原 PPO 的 mini-batch 数值尺度。
- 每个 mini-batch all-reduce 有效样本数；全局为 0 时所有 rank 跳过 actor/critic
  optimizer step，避免 Adam 动量在纯 padding 批次移动参数；`updates` 只计实际 step。
- 采样和 gate 构造异常通过 all-rank phase check 共同退出并写
  `run_failures/update_<n>_<phase>.json`。
- 同目录 resume 修复；新增 world size、episodes/rank、预算、seed、训练/验证 bank
  身份校验。
- 新增 random-init 入口：不加载 B42/240，actor LR 1e-4、critic LR 0.003；
  正式协议改为 600 updates / 9,600 episodes。
- 新增 padding、mini-batch 缩放、故障注入、同目录恢复测试；4-GPU random-init
  3-update smoke 122 s wall、54.9 s 训练记账。

### 117. **完整 episode 采样的固定 10 地块 PPO 实现（仅准备，未开始正式训练）**

- 新增 `collection_mode=complete_episodes`：每 rank 4 条到真实终止的 episode，
  4 卡共 16 条，再更新；不再为凑固定步数 reset，也不在批末预取零步实例。
- 旧 `fixed_steps` 路径保持默认，历史语义不变。
- 变长 DDP 使用全局有效样本计数归一化、全局优势标准化和 mask 填充；所有 rank
  backward/optimizer step 次数一致，padding 不进入 loss/统计。
- 每 episode 独立 GAE；正常终止 bootstrap 0，安全截断保留 bootstrap 并标记；
  失败/截断不丢弃、不补采成功。
- 固定 10 地块 train/valid bank（种子 81000–81009、82000–82029），完整快照、
  manifest、哈希和指纹持久化；B42/240 起始 SHA 已核对。
- greedy 训练/验证曲线分开；评估保存动作序列、每步摘要并独立重放校验。
- 4-GPU 3-update smoke：119 s wall，48 episodes/868 transitions，24 同步
  optimizer steps，门禁通过；200-update 预估约 1.5–2 h（含评估）。
- CPU 边界恢复对照 actor/critic 逐位一致；仅支持 update 边界恢复。
- 新增 7 项测试；完整套件 297/299 通过，2 项失败在 baseline 911da56 已存在。
- 正式训练未启动，未运行 sealed test。

### 116. **固定 10×20 有界诊断：greedy 与采样平均分离**

- 检查 0/460/580/600/780/1000 六个 checkpoint，每实例 16 次采样，共 960 episodes，全部完成；
  不做 best-of-16。
- greedy 与采样平均都显示阶段改善和 580→600 的回退：
  - 780→1000 greedy +130.7 s，sampled +67.8 s [21.0,119.8]；
  - initial→final sampled **−144.7 s** [−183.3,−101.0]，greedy **+1.8 s**。
- 因此 final 的退化不是单一 greedy 问题，也不是纯随机噪声；greedy 相对采样分布的
  优势从 201 s 缩到 55 s，且 70006 的 final greedy 比采样平均慢 186.5 s。
- 实际 LR 恒为 3e-4；KL 0.018–0.027、clip 0.15–0.17、EV 0.93–0.98，没有 v1 式 critic
  失效；600 回退时 critic/EV 反而略好。
- 每个实例 starts 约 1600；transitions 47,264–55,117，fixed bank 不等权。
- 不扩网络、不延长训练；下一步只做动作排名/top-k/温度与 greedy 的有界诊断。
- 报告：`docs/fixed_instance_overfit_sampled_diagnostic.md`。
## 2026-11-01

### 115. **固定 10×20 in-sample 微调完成：best 改善、final 回到起点**

- 从 B42 update 240 微调 1000 updates；51 个评估点全部 10/10 完成。
- best update 780：6960.4 s，比 initial 快 128.9 s、比 NN 快 144.0 s；9/10、10/10 胜。
- final update 1000：7091.1 s，比 initial 慢 1.8 s、比 NN 快 13.3 s；5/5、6/4 胜。
- best 改善集中在 top-3 实例（70.3%），其中 70002 贡献 453.0 s；70003 变差 134.3 s。
- 分项：best 的收益几乎全部来自 nonwork 下降（−134.2 s），work +13.1 s、maneuver −7.8 s；
  final 三项几乎回到初始。
- best 是 51 个 in-sample 点的选择最大值，存在选择偏差；本轮不访问 sealed 集，不报告泛化。
- 报告：`docs/fixed_instance_overfit_results.md`。
## 2026-11-01

### 114. 固定实例过拟合诊断入口（已有模型微调，未启动长训练）

- 新增 `env/fixed_instance_pool.py`：保存固定几何/网格/资源快照及哈希，每轮无放回轮换；
  reset 恢复 pristine 状态，编号不进入策略；checkpoint 保存实例游标/RNG，模板只在 bank 中存一份。
- 新增 `rl/trainer/overfit.py`：继承已有 checkpoint 配置/actor/critic，重置 optimizer 和微调计数；
  复用现有 PPO、DDP rollout 和 all-rank 正确性门禁，不改正式训练主线。
- 默认 10 个 20 地块实例、70000–70009；update 0 执行 NN/原模型基线，周期性完整训练集评估，
  输出逐实例记录、四项时间、相对两条基线的改善和固定集曲线。未完成不取成功子集均值。
- 新增固定集持久化、reset 隔离、真实短 PPO 链路、微调起点一致性和恢复测试；
  协议 `docs/fixed_instance_overfit.md` 明确为样本内拟合诊断，非泛化证明或理论最优。
- 本地新增测试及相关训练回归合计 **31 项通过**；CPU 短链路包括实际参数更新、门禁、
  初始 actor/critic 精确载入、checkpoint 恢复后的参数逐项一致。
- 本地仅执行有界测试。真实 4-GPU smoke 与正式微调留给工作站，未宣称已通过 NCCL 验收。

### 113. **v2 正式 A/B 完成：60000-61599 最终测试；time 目标无稳定优势**

- 六个 v2 run 全部完成；全量最终测试 **1,600 实例 × 7 策略 = 11,200 episodes，全部 100% 完成**。
- 验证选择（`40000-40095`，均 96/96）：A42 380、B42 240、A43 240、B43 280、A44 360、B44 380。
- 总体 scale-equal 配对差（baseline−candidate，正值更好）：
  - NN−A42 **+49.6 s** [+44.3,+54.9]；NN−B42 **+36.3 s** [+30.7,+41.7]；
  - NN−A43 **+84.8 s** [+79.5,+90.2]；NN−B43 **+2.0 s** [−3.9,+8.1]；
  - NN−A44 **−70.2 s** [−77.2,−63.2]；NN−B44 **+52.0 s** [+46.6,+57.5]。
  - A42−B42 **−13.3 s**；A43−B43 **−82.8 s**；A44−B44 **+122.2 s**。
- 结论：**time 目标没有稳定优于 distance**；B42/B43 更慢、B44 更快，种子间方向不一致。
  time 组在 seed42/44 显著优于 NN，seed43 与 NN 不可区分；distance 组在 seed42/43 优于 NN，
  seed44 显著更差。所有策略完成率均为 100%，不能据此谈完成率提升。
- 报告：`docs/maneuver_time_final_report_v2.md`；
  原始表：`coverage_env/results/maneuver_time/formal_fixed_gate_v2/final_60000/`。
- 旧 `50000-51599` 仅历史；新 sealed 测试已使用，不再用于调参或二次选择。

## 2026-10-31

### 112. **门禁补充 v2：回放 NaN、逐对容差、全局闭合日志、故障快照**

- 修复审查发现的四个防护缺口（独立分支 `fix/gate-hardening-v2`，未在线覆盖运行中 v2）：
  1. 回放输出/派生标量显式有限性检查；任何 rank 注入 NaN 都会让所有 rank abort；
  2. CSV 闭合误差改为 all-rank 最大值，不再写本地值；
  3. 相邻 value 改为逐对 \(q_i\) 相对容差再跨 rank MAX，避免一个大 value 放宽其他样本；
  4. 失败快照记录实际最大误差/回放/尾部索引，保存对应 state/next_state/action；
     诊断写入全部包 try/except，barrier 放 finally；NCCL/驱动增加超时与进程组清理。
- 测试：全量 277 项，2 项仍为 `5490b97` 基线失败；2-rank Gloo 的 gap/NaN 注入均
  2/2 abort；回放 NaN、快照索引、逐对容差单测通过。
- 当前 v2 已在 A42 ckpt200 停止后切入 `8b00c59`，从 200 exact resume，输出
  `formal_fixed_gate_v2/`；update201/202 gate 通过。A42 20–200 checkpoint 保留，
  与 220–400 一起纳入验证选择。
- 报告：`docs/maneuver_time_gate_hardening_v2.md`。

## 2026-10-31

### 111. **正确性门禁硬化：all-rank 汇总、更新前 abort、尾部/回放/闭合检查**

- **all-rank 汇总**：`value_state_gap_max` 不再只写 rank0；所有正确性指标在 PPO update 前
  `all_reduce MAX`，有限性 `all_reduce MIN`。日志中的 gap 是四卡最大值。
- **更新前硬门禁**：任一 rank 的相邻 value、尾部 bootstrap、回放 log-prob/value、
  episode reward 闭合、NaN/Inf 或参数有限性失败，所有 rank 在 barrier 后共同 abort；
  驱动队列停止。失败写 `gate_failures/update_N_rank_R.json` + state `.pt` + summary。
- **尾部检查**：用保存的 `next_state` 独立重算 rollout 最后一步 bootstrap；终止要求 0。
- **回放检查**：每 update 抽 4 个 transition，用保存的 state/action 重算 log-prob/value。
- **API**：`value_for_graph(..., *, state)` 强制要求 observation；缺失直接报错。
- **故障注入**：2-rank Gloo rank1 注入、4-GPU NCCL rank3 注入，均 4/4 或 2/2 rank
  共同 abort；真实 ckpt140 一 update 的 all-rank gate：gap 4.77e-6、tail 9.5e-7、
  replay log-prob 4.8e-7、closure 0.0。gate on/off 日志一致，actor 差 5.0e-5，
  小于同任务重复运行 6.7e-5。
- **暂停/恢复**：v2 A42 在 ckpt140 暂停，队列停止；1–140 历史保留在 `formal_fixed/`，
  新监控版本输出 `formal_fixed_gate/`，从 140 exact resume；B42–B44 重新初始化。
  既有 rank0 日志最大 gap 1.9e-5；ckpt140 all-rank 一 update gate 通过。
  启动 SHA `9fbae8b`；A42 update141/142 gate 通过（gap 4.77e-6/5.72e-6）。
- **语义澄清**：`3.34e-6`/`2.86e-6` 是 `value_state_gap_max`，不是参数差。
- **测试**：全量 274 项，2 项仍为 `5490b97` 基线失败；新增 gate/API/故障注入测试通过。
- **报告**：`docs/maneuver_time_gate_hardening.md`。
- **回滚**：回退本提交会移除 all-rank abort 与 required-state API；不应回滚。

## 2026-10-31

### 110. **修复验收通过：新 value gate 与 60000-61599 最终测试集登记，准备重跑 A/B**

- **修复验收**：`c390951` 后，配对短训练 A/B（seed 123，5 updates × 128 steps）通过：
  - DDP `value_state_gap_max`：A/B **2.86e-6**，exact resume 2→5 **3.34e-6**；
  - B 组逐 episode reward 闭合最大误差 **2.13e-14**；
  - 独立 GAE 复算最大差 A **4.31e-6**、B **1.12e-6**；terminal 12 次/128 步，
    rollout 尾片段截断正确；保存/resume 配置一致。
  - 报告：`coverage_env/results/maneuver_time/value_gate/value_gate_report.md`。
- **新测试集**：v2 使用 **`60000-61599`**（每规模 100，共 1,600），在选择完成前不使用；
  旧 `50000-51599` 标为已使用的历史确认集。验证集仍为 `40000-40095`，已反复使用，
  不再称 sealed；选择规则不变。
- **v1 无效**：`869bdd4` 的 6 个 A/B run 全部受 next-value bug 影响；不续训旧 checkpoint。
  v2 从随机初始化重跑，网络/reward/预算/U{5..20}/固定 UAV 均不变，不新增 clipping/
  PopArt/平衡采样/解码策略。输出改到 `formal_fixed/`。
- **测试**：全量 272 项，2 项仍为 `5490b97` 基线失败；新 value/rollout 边界测试通过。
- **启动脚本**：`scripts/maneuver_time/value_gate.py`、更新后的
  `scripts/maneuver_time/run_formal.py`（新 out-root / gate-report）。
- **状态**：本提交后启动 v2 六个正式 run；启动清单和 SHA 记录在
  `coverage_env/results/maneuver_time/formal_fixed/preflight_and_manifest.json`。

## 2026-10-31

### 109. **GAE bootstrap 实现错误：next_value 丢失 heading，6 个正式 A/B run 受影响**

- **审计发现**：`next_value` 在 DDP/单进程 trainer 中只传 `environment`，未传
  `next_state`；`CoveragePolicy._global_sources` 回退到环境 UAV 对象，后者没有
  `heading`，导致 bootstrap 的 UAV 特征缺少方向三通道。下一步 actor 前向使用带
  heading 的 state，因此 `next_value_t` 与 `value_{t+1}` 不是同一状态的值。
- **量化**：同一状态 `V(state)` 与 `V(environment)` 在 heading 有效后差 3.65（5 地块）；
  B43 update 381 的相邻 transition `next_value − 下一步 value` 最大 **149.56**、
  p95 **102.68**；update 387 replay 最大 **174.17**、p95 **73.01**。B43 的
  44,326 critic loss 与正 return（+8.64/+48.08）出现在这一错误之后。
- **修复**：`PPOAgent.value_for_graph(..., state=None)` 显式接收 state 并传给
  `encode_graph`；`DistributedTrainer` 与单进程 `Trainer` 均传 `state=next_state`。
  新增回归测试 `test_bootstrap_value_uses_the_next_observation_heading`。
  修复后同一 update 381 的相邻 gap 最大 **9.16e-5**。
- **审计确认未受影响**：48 个 B43 episode 的 `Σreward` 与
  `−(T−A/80)/100` 最大误差 **7.1e-15**（42 完成、6 尾片段、0 失败）；
  独立 GAE 复算与 `compute_advantage` 最大差 **5.2e-5**（float32 舍入）。
  错误在 bootstrap 输入，不在 reward 公式或 GAE 递推。
- **统计账本**：6 个 run 的 `starts−completed` 均恰好 **1,600 = 400 updates × 4 ranks
  × 1 个尾片段**；`field_counts`/`balanced_reward` 只统计完成 episode，且
  `balanced_reward` 仅 rank0。完成 episode 的 5/20 占比不是 reset/transition 占比；
  逐 transition 规模未记录，不能据此做平衡采样。
- **受影响实验**：6 个正式 A/B run（`869bdd4`）全部受影响；DDP 门槛的 loss/GAE
  目标也受影响（环境/时间/服务时间检查仍有效）；单进程 Trainer 同样受影响。
  最终测试 `50000-51599` 的数值只描述旧权重，不能作为修正后方法结论；测试集已使用。
- **下一步**：未重训。需在同一修复 SHA 上重跑 6 个正式 run，并在训练前重新约定
  sealed 测试种子；先验证 GAE target 一致性、reward 闭合和规模账本，再讨论 critic/
  greedy/采样。
- **报告**：`docs/maneuver_time_value_audit.md`；旧报告已加审计后更正横幅。
- **回滚**：回退 `c390951` 会把 heading 特征重新从 bootstrap 中丢失，不应回滚。

## 2026-10-31

### 108. **正式 A/B 的有边界训练诊断：先升后降、B43 critic 发散、A43 greedy 解码失败**

> **审计后状态（见 109）**：本条目关于 B43 “critic 发散”、5/6 后期退化、A43
> “greedy 解码失败为主”和规模采样偏差的表述，已被 next-value 实现错误审计修正；
> 保留原文用于对照，结论以 109 与 `docs/maneuver_time_value_audit.md` 为准。

- **诊断范围**：只用固定验证集 `40000-40095`（96 实例，每规模 6 个），不训练、不改代码、
  不用最终测试集选择；对 6 个正式 run 的全部 20 个 checkpoint 导出逐规模时间、训练指标、
  规模采样占比，并对 20/最佳/400 三个 checkpoint 做 sampled-vs-greedy 对照。
- **不是单纯验证集噪声**：6/6 个 run 的最佳 update 都在 20–380；5/6 个 run 的
  “最佳 − update 400”配对差 95% CI 不含 0（仅 B42 不显著）。最佳 update：
  A42=380、B42=380、A43=100、B43=20、A44=80、B44=240。
- **种子分类**：
  - 持续学习：A42（20→380 改善 302 s）、B42（161 s），400 仍显著好于 20；
  - 先升后降：A43（100→400 慢 212 s）、A44（80→400 慢 196 s）、B44（240→400 慢 151 s）；
  - 基本未学：B43 最佳就是 update 20，400 慢 316 s，critic loss 在 update 387 达
    **44,326**，update 400 的 explained variance 为 **−0.0015**。
- **greedy vs sampled**：A43 最佳→400 的 greedy 慢 212.5 s，但单次采样只慢 35.8 s
  （CI 含 0），greedy−sampled 差从 183 s 缩到 6 s ⇒ 主要是 argmax 解码失败；
  B43 为 316 s vs 64 s（critic 发散为主）；A44/B44 的 sampled 也显著退化
  （109 s/101 s）⇒ 分布层问题。A42/B42 两者同步改善。
- **训练指标**：balanced reward 在 6/6 run 后期都变好或持平，但 A43/B43/A44/B44
  验证时间变差；A43/A44 后期验证态熵明显下降（4.97→4.08、5.00→3.75），B44 反而上升
  （3.59→4.64）。B43 的 return_std/advantage_std 达 253.8/186.9，远高于 A42/B42。
- **规模采样**：逐 reset 仍是 `U{5..20}` 均匀；但完成 episode 占比为 5 地块 7.19%、
  20 地块 5.45%，是固定 128 步 rollout 的副产物。A42/B42 同样受影响且仍在学习，
  所以它是候选因素，不是已证实的唯一原因；逐 transition 占比未记录。
- **结论/建议**：保留 NN 为可部署基准；不要直接提高转弯权重或延长全部训练。
  先处理 critic 稳定性、A43 类 greedy 解码、峰值早停；per-scale 平衡 rollout 和
  A/B reward 组件拆分应作为后续有边界对照，不在本轮追加。
- **产物**：`docs/maneuver_time_diagnostic.md`；曲线/指标/采样 CSV 在
  `coverage_env/results/maneuver_time/diagnostics/`（gitignore）；图在
  `docs/maneuver_time_diagnostics/`。
- **回滚**：仅删除本诊断报告/图/CHANGELOG 条目；训练产物与 SHA `869bdd4` 不受影响。

## 2026-10-31

### 107. **机动时间正式 A/B 完成：统一模型未超过 NN，time 目标未降低总时间**

- 训练/评估代码仍为 **`869bdd432e092752df308cc4042356d11066c4f9`**；本提交只新增最终报告，
  不改训练/评估代码。6 个正式 run 全部完成，每个 400 updates × 128 rollout × 4 GPU，
  全局 transitions 204,800、同步优化步 3,200；逐卡/全局吞吐见各 `run_summary.json`。
- **固定验证集选择**：6 个 run 的全部 20 个候选都是 **96/96 完成**，可靠性门槛通过；按
  规模等权平均 `total_time` 选出一个统一 checkpoint/seed：A42=380、B42=380、A43=100、
  B43=20、A44=80、B44=240。
- **最终测试**：`50000-51599` 共 **1,600** 个新实例；NN、A、B 全部 **1,600/1,600 完成**；
  覆盖率 0.9975–0.9996；无失败动作、无能量/载荷越界、无 return-infeasible；时间闭合
  误差 ≤ 5.5e-12 s。
- **总体规模等权模型时间**：NN **4,268.9 s**；A42 4,281.5（慢 12.6 s，95% CI
  [−18.4,−6.8]）；B42 4,382.6（慢 113.8）；A43 4,479.1（慢 210.3）；B43 4,446.4
  （慢 177.6）；A44 4,484.5（慢 215.6）；B44 4,550.1（慢 281.3）。
- **A−B**：每实例先对 3 个种子平均，pooled A−B = **−44.7 s**（95% CI [−49.9,−39.7]，
  负值=A 更快）；逐种子 seed42 −101.1、seed43 +32.7、seed44 −65.6，**符号不一致**，
  不能声称 B 稳定优于 A。
- **机理**：三种策略 `work_base` 几乎相同、机动时间约占总时间 10%；策略比 NN 多出的
  时间主要来自 `nonwork_base` 转场。B 的机动时间差异很小且方向不一致；pooled 上
  B 的转场更高，因此 time 目标没有降低总时间。A42 最接近 NN：5/6/19 点估计略优但 CI 含 0，
  9/11/15/17 显著更慢；没有任何规模显著更快。
- **报告**：`docs/maneuver_time_final_report.md`；详细逐规模四分项见
  `coverage_env/results/maneuver_time/formal/final/final_report.md`（不入库）。
  时间指标仍为「模型估计的飞行时间，含机动损耗，不含未建模的补给服务及起降耗时」，
  不是真实飞行测量；A/B 比较完整目标方案，不声称只隔离转弯项或面积抵扣项。
- **回滚**：仅删除本报告/CHANGELOG 条目；训练产物与 SHA `869bdd4` 不受影响。

## 2026-10-30

### 106. **训练门槛：固定验证集选择、DDP 吞吐记录与真实 GPU exact-resume 验证**

- **固定验证集实现**：新增 `coverage_env/rl/evaluation/maneuver_eval.py`，验证种子
  `40000-40095`（每规模 5–20 各 6 个），最终测试 `50000-51599`（每规模各 100 个）。
  选择规则按本提交的协议执行：**完成数量优先**；仅当候选完成全部 96 个实例时，才比较
  规模等权平均 `total_time`；若无人全完成，报告可靠性门槛失败并取最高完成数中较早 update；
  完成数相同但未全完成时**不比较**不同成功子集的平均时间。该逻辑有 12 项单元测试。
- **DDP 统计**：`DistributedTrainer` 现在按卡/全局记录 transitions、episodes、同步优化步、
  墙钟、规模直方图与几何刷新数；`run_summary.json` 随每次训练落盘。checkpoint 同时保存
  rank 统计与 `initial_actor_sha256`，用于证明同 seed 的 A/B 从相同初始权重开始。
- **真实 4×RTX 5090 DDP 短链路**（`scripts/maneuver_time/gate_ddp.py`，time 模式，
  3 updates × 128 steps）：39 项专项测试之外，以下门槛全部通过：
  - 参数确实更新；loss/KL/entropy/梯度有限；reset 后累计时间与闭合误差均为 0；
  - 160 次 reset 覆盖 5–20 全部 16 个规模，160 个不同几何；
  - 补给/最终返航机动费用非零，且每次返回的 base/extra 与执行前 `path_time` 独立参考
    在 1e-9 内一致；非零服务时间下 reward 恒等式误差 < 1e-14；
  - exact resume 的配置、update index、RNG/环境/优化器 payload、更新日志指标与未中断运行
    一致；参数漂移不超过两个**完全相同全新任务**之间的漂移包络。
  - 该 GPU 栈不逐位可复现：3 updates 后两个全新任务的 actor 最大差约 `6.4e-4`
    （CUDA scatter/NCCL 顺序），因此不把逐位相等作为 exact-resume 判据，也不声称已获得
    逐位可重复训练。
  - 实测吞吐 **36.2 s/update**，400 updates 约 **4.0 h/任务**，6 任务串行约 **24 h**
    （不含验证/最终测试）。
- **全量测试**：268 项中 2 项失败，均为 `5490b97` 基线已存在的失败，已在独立 worktree
  复现（`test_uav` 仍按旧 alpha 期待 40 Wh，实际 16 Wh；`test_nearest_neighbor_episode`
  5 地块 0/10 完成，执行器 payload 比预检多 0.1）。新增协议测试 12 项全过。
- **正式训练配置（冻结）**：A=distance / B=time，seed 42/43/44，400 updates，
  rollout 128，每 20 updates 保存，`candidate_attention=false`，固定 UAV（speed 8、
  width 10），4 GPU world_size=4，6 任务串行，顺序 A42/B42/A43/B43/A44/B44。
  每个任务全局 transitions 204,800、同步优化步 3,200。
- **启动脚本**：`scripts/maneuver_time/run_formal.py`；启动前写入 SHA、有效配置、命令、
  数据划分、硬件、初始 hash、gate 摘要与预算，并在每个任务后校验 checkpoint 数量、
  transition 总数与初始参数 hash。
- **边界**：本轮 A/B 比较完整目标方案，不声称只隔离转弯项或面积抵扣项；时间指标仍为
  「模型估计的飞行时间，含机动损耗，不含未建模的补给服务及起降耗时」，不是真实飞行测量。
- **回滚**：删除新增评估/启动脚本并回退本提交；基线 `27625b6`（不含本门槛实现）。

## 2026-10-29

### 104. **机动时间目标：方向特征、时间账本、时间 reward 与协议（未启动训练）**
- **分支**：`codex/maneuver-time`；提交 `1e26f9e`、`0d09a77`、`4e86e8c`、`c6c43f3`
- **冻结约束**：Action 三元组不变 ✓、workload 由环境计算 ✓、自动补给 ✓、GNN/Policy 主体 ✓、
  `gamma = 1.0` ✓、原距离/能量/载荷账本保留 ✓。**未引入**主动返航 / 排序预训练 /
  rollout baseline / 新归一化 / 按实例归一化 reward ✓

- **机动时间代理（纯角度，规划成本代理，非动力学模型 ✗）**：

  ```
  Δt_turn(θ) = τ_π · (|θ|/π)^p      τ_π = 3.0 s, p = 2.0
  ```

  - 只依赖**方向**，不含相邻线段长度 ✓ ⇒ 对**重复点 ✓、共线细分 ✓、
    转角处拆分 ✓、直线处拆分 ✓** 均**不改变成本**（实测差异 0.0 ✓✓）
  - **已撤回的表述** ✗：早期「短段裁剪到线段一半、再按比例缩小惩罚」**不能**证明
    达到过弯速度或满足加减速限制 ✗ —— 该版本已整体移除，不做任何物理正确性声明 ✓
  - `τ_π = 3.0 s` 仅为**敏感性参考情景** ✓，**不是已标定的掉头时间** ✗，
    不得据 PPO 胜负选参 ✗

- **方向可观测性（必须解决的冲突 ✓）**：
  - 转角成本在「上一有效航段 → 当前首段」的衔接处结算 ✓ ⇒ 方向必须可观测 ✓
  - 原 `get_state()` **无任何方向字段** ✗ ⇒ 若直接使用会构成**部分可观测** ✗
  - 已加：`uav_states` 的 `heading` / `heading_valid` ✓；UAV 特征 **13 → 16 维**
    `[valid, cosθ, sinθ]` ✓（`uav_dim = 16` ✓）
  - 补给返航后 `heading_valid = False` ✓ ⇒ **停机不计连续飞行转角** ✓
  - ⚠️ **旧 checkpoint 不兼容** ✗（13→16）⇒ **明确拒绝加载** ✓，不静默补维 ✗

- **时间账本（四项互斥，环境执行层计算 ✓）**：

  ```
  T_total = T_work_base + T_nonwork_base + T_maneuver_extra + T_service
  ```
  - `T_work_base = coverage_distance / cruise_speed` ✓
  - `T_nonwork_base` = 入口/出口/扫描线连接等其余基础飞行 ✓
  - `T_maneuver_extra` = 代理额外时间 ✓
  - `T_service = 0`（本轮不建模 ✓）
  - 指标名称：**「模型估计的飞行时间，含机动损耗，不含补给服务及起降耗时」** ✓
  - **实测闭合**：分段和 − `time_total` = **0.000000 s** ✓（8 步 episode ✓）

- **修复的真实 bug** ✗→✓：返航/补给段的 `calculate_reward` 收到 `return_feedback`，
  但其中**没有 `time_total`** ✗ ⇒ 时间模式下**最终返航免费** ✗。
  已在调用前写入 `time_total = distance / cruise_speed` 且 `coverage = 0` ✓。

- **时间 reward（新增模式 ✓，距离模式完整保留 ✓）**：

  ```
  r_t = -(ΔT_t - ΔA_unique,t / (coverage_width × nominal_work_speed)) / T_scale
  ```
  - 只抵扣**本步新覆盖面积** ✓；重复覆盖抵扣为 **0** ✓（实测 ✓）
  - `T_scale = 100` 全局固定 ✓，**不按**实例面积/地块数/参考策略归一化 ✓
  - **实测恒等式**：Σreward 与 `-(T - A/(w·v))/T_scale` 误差 **+0.000000** ✓
  - 模式切换**确实改变真实 step 输出** ✓（distance −21.31 vs time −7.57 ✓）

- **能耗**：**保留旧模型** `E = 0.08·d + 0.02·A` ✓，**独立于时间** ✓，
  **不声称**机动新增时间已转化为真实能耗 ✗（对应审查的 A 方案 ✓）

- **测试**：新增 15 项（`test_maneuver_time.py`）✓ —— 直线免费 ✓、反向 = τ_π ✓、
  直角按角度缩放 ✓、转角/直线拆分不变 ✓、共线插入与重复点不变 ✓、账本闭合 ✓、
  reward 恒等式 ✓、重复覆盖无抵扣 ✓、模式切换生效 ✓、距离模式保持原公式 ✓、
  `gamma = 1.0` ✓、方向特征 16 维且无效时后三位为 0 ✓
  全量 **254 项**，仅剩 **2 个改动前即存在的失败** ✓

- **实测（NN 基线，5/10/20 地块）**：

  | 地块 | 步数 | 距离 | 总时间 | 机动 | 机动占比 | 补给 |
  | --- | --- | --- | --- | --- | --- | --- |
  | 5 | 10 | 11,792 m | 1,717 s | 243 s | **14.2%** | 3 |
  | 10 | 20 | 21,839 m | 3,080 s | 350 s | **11.4%** | 7 |
  | 20 | 41 | 56,664 m | 7,767 s | 684 s | **8.8%** | 15 |

- **混合规模与性能**：160 次 reset 覆盖 **5–20 全部 16 个规模** ✓（每规模 7–17 次 ✓）；
  20 地块 forward **62 ms** ✓、`env.step` **157 ms** ✓
- **协议**：`docs/maneuver_time_protocol.md` ✓（A/B 仅 reward 不同 ✓、`U{5..20}` ✓、
  验证集 `40000-40095` ✓、测试集 `50000+` ✓、预算 **400 updates** ✓、
  checkpoint 规则 ✓、训练后冻结 ✓）
- **状态**：**训练未启动** ✓（按用户指令暂停 ✓）
- **回滚方法**：`git revert 1e26f9e 0d09a77 4e86e8c c6c43f3`（不涉及训练产物 ✓）

### 103. **转弯账本与两处自我更正（含数据读取回归测试）**
- **不改变奖励与训练** ✓；本轮只做测量与归档 ✓
- **两处自我更正（必须记录，防止误用旧数据）** ✗：
  1. 我此前报告「同状态门组合无法改变转弯」✗ —— **错误** ✗。
     原因：审计脚本用 `getattr(result, "coverage_path")` 读取 `info["result"]`，
     而该对象是 **dict** ⇒ 路径全为空 ⇒ 扫描线反向/拐角/航向**恒为 0** ✗。
     我基于该零值进一步断言「转弯惩罚对门选择是常数、无优化空间」✗ —— 一并**撤销** ✗。
  2. 修正后重测：门选择**强烈改变扫描结构** ✓ ——
     扫描结构签名相同 **0/240** ✗；反向次数极差中位 **5.0** ✓（97% 快照有差异 ✓）；
     完整动作拐角极差中位 **11.0** ✓（100% 有差异 ✓）；
     拼接处航向极差中位 **202°** ✓（100% 有差异 ✓）。
     **同覆盖面积 ≠ 同覆盖区域** ✓（面积 `(max−min)/mean = 0` ✓，但区域形状不同 ✓）
- **数据读取回归测试（10 项，全部通过）** ✓ —— `coverage_env/tests/test_turn_ledger.py`
  + `coverage_env/rl/evaluation/turn_ledger.py`：
  - 缺必需字段 ⇒ **`KeyError`** ✓（不再静默取空 ✓）
  - 覆盖成功且面积 > 0 但路径/扫描段为空 ⇒ **`ValueError`** ✓
  - 面积 = 0 时允许空几何 ✓（区分「无覆盖」与「读取失败」✓）
  - **已知含反向的真实路径 ⇒ 航向非零** ✓；直线路径 = 0 ✓
  - 真实 episode：**距离闭合 0.000000 m** ✓、完整轨迹航向非零 ✓、逐地块访问一致 ✓
- **三层账本**（`turn_ledger.json`，20 实例 × NN/PPO ✓）：
  - 每次访问 ✓、每个地块 ✓、全任务 ✓（全任务量取自**完整实际执行轨迹** ✓，
    不是把各次 `coverage_path` 拼接 ✗；补给停机点单列 ✓）
- **闭合验证** ✓：
  - **距离**：`D_完整轨迹 − summary.total_distance` 最大误差 **0.000000 m** ✓（NN 与 PPO ✓）
  - **航向**：`ε_θ = Θ_完整 − (ΣΘ_段内 + ΣΘ_拼接处)` 抽样 10 例，**最大绝对值 0.000000000°** ✓
    （顶点分类覆盖全部顶点；补给停机点被排除在连续飞行转弯之外 ✓）
  - 说明：`完整航向 − 覆盖段内航向 = 4,256° / 3,415°` 是**统计范围之差** ✓，**不是闭合误差** ✗
- **NN / PPO 逐实例配对（20 实例，实例聚类 CI）** ✓：

  | 指标 | NN − PPO | 95% CI | 负/平/正 |
  | --- | --- | --- | --- |
  | **完整轨迹距离** | **+309.8 m** ✓ | **[+109.2, +519.6]** ✓ | 7/0/13 ✓ |
  | **访问次数** | **+0.70** ✓ | **[+0.25, +1.15]** ✓ | 2/8/10 ✓ |
  | 转弯事件数 | +9.65 ✓ | [−0.75, +20.20] ✗ | 7/0/13 |
  | 完整轨迹航向 | +657.8° ✓ | [−342.0, +1664.0] ✗ | 8/0/12 |
  | 覆盖段内航向 | +432.5° ✓ | [−520.9, +1363.4] ✗ | 9/0/11 |
  | 补给次数 | 0.00 | [0.00, 0.00] | 0/20/0 |

- **同快照门选择配对（150 快照，`gate_turn_audit2.json` 最终版）** ✓：
  NN − PPO 距离 **+30.06 m**，CI **[+13.01, +48.26]** ✓，负/正 52/67 ✓
  —— 这是**单步点估计的配对区间** ✓，**不能当作整局收益** ✗
- **本批次可下的限定结论** ✓：
  - **确认**：PPO 完整轨迹距离更短 ✓、访问次数更少 ✓
  - **尚未确认**：转弯事件数或累计航向更少 ✗（CI 均含 0 ✓）
- **归档与哈希** ✓：
  - `results/INVALID/gate_turn_audit_v1_INVALID.json`（作废版 ✓，sha256 前 16 位 `e7ff81de4c3285ab` ✓）
  - `results/gate_turn_audit2.json`（有效版 ✓，`a0d1f8a1bf8008c9` ✓）
  - `results/turn_ledger.json`（整局账本 ✓，`cafd2c7d7e4565a5` ✓）
  - `gate_turn_audit2.json` 的**首次运行未留存** ✗（崩溃且被删除 ✓，已在 `INVALID/README.md` 说明 ✓）
  - 三者**一一对应** ✓：旧门审计 → 修正门审计；整局账本**不能**替代门审计 ✓
- **行为归因到此结束** ✓。下一步进入**机动成本模型设计** ✓：
  先做**离线时间成本评估** ✓（机型/作业与转移速度/转弯控制/加减速限制 ✓；
  区分连续转弯、扫描线掉头、补给停机与重新起飞 ✓；用冻结轨迹做参数敏感性 ✓），
  **成本定义与参数依据明确之前，不设定任意转弯惩罚系数** ✗
- **回滚方法**：无训练/奖励改动 ✓；如需撤销记录，`git revert <本提交>`

### 102. 转弯诊断第一步：冻结策略与 NN 的配对测量
- 新增 turn_audit，区分扫描作业段反向次数、覆盖路径几何拐角和累计航向变化；忽略重复点与共线离散点。
- 同实例冻结 checkpoint 与 NN 配对输出原始距离、覆盖面积、覆盖率、访问次数和完成状态；保存配置及阈值。
- 不将几何拐角直接当作真实掉头能耗，尚未修改 reward、资源约束或执行模型；后续物理成本需校准。
- 四项手算几何回归测试通过。真实 checkpoint 配对结果需另行运行，不能预先声称 PPO 减少转弯。

## 2026-10-28

### 101. **修复后长训练（seed 42）：三个规模全部显著优于 NN**
- **代码**：`c9ead02`（含训练审查全部修复 ✓），**随机初始化** ✓，5–20 地块 ✓
- **运行**：600 updates ✓，`rollout_steps=256` ✓，cosine LR ✓，`ppo.gamma=1.0` ✓，
  checkpoint 每 20 ✓，**训练期间无并行评估** ✓（避免 CPU 争用 ✓）
- **墙钟**：约 **10.1 h** ✓（22:51 → 08:58 ✓），与 seed 43 的 10.4 h 一致 ✓
- **结果（sealed 测试集，20 实例/规模，实例聚类 CI）**：

  | 规模 | ckpt_600 vs NN | 95% CI | 相对提升 | 访问次数 | 覆盖率 | 完成 |
  | --- | --- | --- | --- | --- | --- | --- |
  | **5** | **+242 m** ✓ | **[+61, +478]** ✓ | +2.2% | 8.70 vs 9.05 ✓ | 0.9978 | 20/20 |
  | **10** | **+482 m** ✓ | **[+186, +789]** ✓ | +2.0% | 18.40 vs 19.90 ✓ | 0.9990 | 20/20 |
  | **20** | **+1078 m** ✓ | **[+659, +1508]** ✓ | +2.1% | 36.35 vs 40.35 ✓ | 0.9999 | 20/20 |

  **三个规模的 CI 均不含 0** ✓✓，能耗也更低（20 地块 8,638 vs 8,724 ✓）
- **与旧的（作废）长训练的对比**（同 init / 同测试集 ✓，仅代码不同 ✓）：

  | 规模 | 旧 ckpt_600 | 修复后 | 变化 |
  | --- | --- | --- | --- |
  | 5 | +125 m，CI 含 0 ✗ | **+242 m，CI [+61,+478]** ✓ | 转显著 ✓ |
  | 10 | +126 m，CI 含 0 ✗ | **+482 m，CI [+186,+789]** ✓ | 转显著 ✓ |
  | 20 | +487 m ✓ | **+1078 m，CI [+659,+1508]** ✓ | 幅度翻倍 ✓ |

  ⇒ **修复 dropout 重放与 critic 不同步后，效应量显著变大** ✓；
  旧数据被低估 ✗，新数据是三规模一致的正向证据 ✓
- **曲线（四个节点）**：

  | 规模 | 100 | 200 | 400 | 600 |
  | --- | --- | --- | --- | --- |
  | 5 | +60 | **+295** | +161 | +242 |
  | 10 | **−620** ✗ | −99 | +112 | **+482** |
  | 20 | **−1169** ✗ | +212 | +433 | **+1078** |

  100 轮时大实例**显著更差** ✗（−620 / −1169，CI 不含 0 ✓），200–400 追平，600 显著领先 ✓
- **预注册判据**：① 三规模 CI 下界 > 0 ✓ **满足**；② **3/3 种子** ✗
  ⇒ **仅单种子，不能宣布完整判据通过** ✗
- **不能声称**：3 种子稳健性 ✗、优势粒度/基线替换消融已恢复 ✗（未重跑 ✓）、长期多卡稳定性 ✗
- **产物**：`coverage_env/results/long_train_fixed/seed42/`（30 个 checkpoint ✓）、
  `test_{5,10,20}f.json`、`final_eval.log`
- **回滚方法**：无代码改动（本条只记录运行结果 ✓）

### 100. 修复后 DDP 短 smoke 验收（3 updates，4 卡）
- **目的**：确认 `7dfebde` 的训练审查修复在**真实 4 卡 DDP** 上生效
  （修复文档明确：CPU/Gloo 验证不等于多 GPU/NCCL ✓）
- **运行**：`--num-updates 3 --seed 42 --rollout-steps 128`，每 update 存 checkpoint ✓

  | update | reward | coverage | actor_loss | critic_loss | eps |
  | --- | --- | --- | --- | --- | --- |
  | 1 | −124.6 | 32.7% | −0.0689 | 16.13 | 5 |
  | 2 | −117.7 | 89.4% | −0.0414 | 27.50 | 4 |
  | 3 | −122.4 | 24.6% | −0.0120 | 21.89 | 5 |

  `mean_ep_fields` 10.0 → 11.8 ✓（5–20 地块分布生效 ✓）
- **checkpoint 内容验收** ✓：`actor` / `actor_optimizer` / `critic` / `critic_optimizer` /
  **`format_version`** / **`provenance`** / **`resolved_config`** / **`rng_state`** /
  **`rank_runtime`** / **`training_metadata`** 全部存在 ✓✓
  ⇒ 审查项「checkpoint 不能精确恢复」已修复 ✓
- **确定性重放** ✓：`test_train_mode_changes_log_probs_eval_mode_does_not` 断言
  eval 模式重算概率差 < 1e-9 ✓ 且 train 模式确实改变概率 ✓
  ⇒ **首 epoch 的 ratio = 1 由确定性保证** ✓
- **广播数学** ✓：实测 `_broadcast_episode_returns` 输出 `[-6,-6,-6]` ✓
  （此前是 `[-3,-3,-3]` ✗），截断尾段优势置零 ✓
- **`RUN_DDP_TESTS=1` 两进程验收** ✓（`test_two_rank_runtime` OK）：
  - critic 初始 bias 各 rank 统一为 −6.0 ✓
  - `assert_rank_parameters_equal` 覆盖 actor / critic ✓
  - **exact resume 后逐张量与原模型相等** ✓
  - 跨 rank 有效样本数聚合正确（rank0=3 ✓, rank1=0 ✓）✓
  - resume 后再验全 rank 参数一致 ✓
- **ratio / clip 数据说明（口径）**：日志的 `ratio_std` = 0.2045 / 0.1268 / 0.0899，
  `clip_frac` = 0.346 / 0.158 / 0.068 —— 这是**4 个 PPO epoch 的聚合值** ✓，
  **不是「更新前」的值** ✗（首 epoch 后权重已变 ✓）；「更新前 ratio = 1」由上述
  确定性测试保证 ✓，不应拿聚合值判断该验收项 ✓
- **全量测试**：225 项，仅剩 2 个改动前即存在的失败 ✓
- **边界（必须随结论引用）**：
  1. 本次只跑 **3 updates** ✓ ⇒ **不构成训练有效性证据** ✗
  2. 多 GPU/NCCL 的**长时间稳定性**未验证 ✓（只跑了几分钟 ✓）
  3. **历史消融结论未恢复** ✗（优势粒度 / 基线替换仍需重跑 ✓）
  4. **不能**声称修复后性能会提升 ✗
- **回滚方法**：无代码改动（本条只记录验收 ✓）

### 100. 训练审查后续修复：回报、配对、截断与精确恢复
- 修正广播回报累计与未完成轨迹处理；GAE critic 目标保持独立，截断允许 bootstrap。
- NN 基线复制当前状态、不 reset；统一 reward shaping 和 UAV 随机化规则。
- 增加完整配置、RNG、环境及各 rank 状态 checkpoint，区分 exact resume 与 finetune。
- 评估读取 checkpoint 配置；完成局日志与部分轨迹分开；距离四项采用互斥统计并检查闭合。
- 新增实际 update 分发、恢复等价性及两进程 Gloo 回归测试；未启动正式训练。
- 详细说明及历史结果适用边界：`docs/training_audit_repairs.md`。回滚以本条对应 Git 提交为单位，保留历史 checkpoint。

## 2026-10-25

### 99. **训练流程审查的 P0/P1 修复与受影响记录更正**
- **审查来源**：外部审查报告（本机路径不可达，结论已在本机独立复现 ✓）
  五项 + 附项**全部确认成立** ✗：dropout 模式不一致、critic 多卡 bias 不一致、
  广播优势取错值、NN 基线换了实例、`--set` 被 CLI 默认值覆盖、`main()` 重复两次
- **本次修复（默认主线）**：
  1. `distributed.py`：采样与 PPO 重放**统一使用确定性模式**（`actor.eval()` /
     `critic.eval()`）✓ —— DDP 同步梯度与 `module.training` 无关 ✓，`eval()` 不关 autograd ✓
  2. `ppo.py` `_warm_start_value_bias`：先 `all_reduce` 求 sum/count，再**各 rank 写同一值** ✓
  3. `distributed.py`：`--ppo-epochs` / `--batch-size` 默认改为 **None** ✓，
     `--set` 不再被静默覆盖 ✓
  4. 去掉重复的 `__main__` guard ✓（此前直接 `python -m` 会训练两遍 ✓）
- **新增回归测试 6 项**（`test_training_audit_fixes.py`）：
  - eval 模式重算概率一致 ✓ / train 模式确实改变概率（证明 dropout 存在）✓
  - `--set` 优先级（CLI 默认 None）✓
  - **末端 GAE 目标 ≠ 整局回报**（固化正确语义）✗→✓
  - 只有一个 `__main__` guard ✓
  - critic warm start 跨 rank 归约 ✓ + 无 DDP 时写本地均值 ✓
- **受影响记录（保留，标注作废）** ✗：
  - 条目 **93/94**（优势粒度 broadcast vs GAE）：广播数学错误 ✗ ⇒ **作废**
  - 条目 **95/96**（优势基线替换）：数学错误 ✗ **且 NN 基线换了实例** ✗ ⇒ **作废**
  - 条目 **93 的 epochs 4→1 消融**：`--set` 被覆盖，**实际未生效** ✗ ⇒ **作废**
  - **长训练（3 种子 × 600）**：受 dropout 重放不一致 + critic 不同步影响 ✗
    ⇒ 「从随机初始化训练有效」的结论**需要重新验证** ✗
- **不受影响的结论** ✓：冻结策略的**任务距离实测值** ✓（`total_distance` 与 reward 无关这条路径 ✓）、
  覆盖率/完成率/能耗 ✓、距离分项修复（条目 97/98 ✓）
- **尚待修复**：广播数学（用 reward 按 episode 累计 ✓）、NN 基线复用同一快照 ✓、
  A/B 的 UAV 分布统一 ✓、checkpoint 保存完整配置/rng ✓
- **回滚方法**：`git revert <本提交 SHA>`

### 98. **成本结构（修正口径）：PPO 的节省一致来自「补给往返」与「返航」**
- **前提**：条目 97 修复了 `info` 的距离分项（四项真正闭合 ✓），本条目用**修正口径**重算
- **数据**：三个规模，各取测试集实例 ✓，NN vs PPO（`long_train/seed42/ckpt_update_600.pt` ✓）
  —— 5 地块 20 实例 ✓、10 地块 10 实例 ✓、20 地块 10 实例 ✓
- **结果（四项之和与 `total_distance` 之差均为 +0.0 ✓）**：

  | 规模 | 项 | NN | PPO | **PPO−NN** |
  | --- | --- | --- | --- | --- |
  | 5 | 覆盖 / 转场 / 补给 / 返航 | 114,801 / 68,057 / 28,040 / 11,024 | 114,137 / 69,715 / 25,816 / 9,759 | **−664 / +1,658 / −2,224 / −1,265** |
  | 10 | 同上 | 121,720 / 77,599 / 38,429 / 7,365 | 121,708 / 80,886 / 36,373 / 5,474 | **−12 / +3,287 / −2,056 / −1,891** |
  | 20 | 同上 | 229,432 / 170,544 / 101,896 / 10,465 | 230,180 / 173,992 / 94,957 / 7,408 | **+748 / +3,448 / −6,939 / −3,057** |

- **三条与规模无关的一致结论** ✓：
  1. **节省全部来自「补给往返」与「返航」** ✓（三个规模都是负 ✓）
  2. **覆盖基本不变** ✓（−664 / −12 / +748 ✓，相对总距离 ≤0.15% ✓）
  3. **到入口的转场反而增加** ✗（+1,658 / +3,287 / +3,448 ✓）
- **机制**：访问次数减少（5：9.05→8.80 ✓；10：20.30→19.00 ✓；20：39.30→36.10 ✓），
  但单次绕得更远 ✓ ⇒ **收益来自「合并零碎访问 → 少回补给站」** ✓，不是「每趟更省」✗
- **与早前 H1 的一致性**：H1 中 `largest` 规则「访问更少但转场更多」**反而更差** ✗ ——
  说明**单纯减少访问不够，必须同时减少补给往返** ✓；PPO 恰好做到了后者 ✓
- **规模趋势**：补给+返航占比 NN 17.6% → 18.7% → **21.9%** ✓，PPO 的削减随之增大 ✓
  ⇒ 与 20 地块效应量最大（+744 m / +1.15%）**一致** ✓
- **数据文件**：`coverage_env/results/long_train/cost_structure.json`（5 地块）、
  `cost_structure_scale.json`（10/20 地块）
- **口径说明**：本条用的是「覆盖 + 转场 + 补给 + 返航 = total」的**新口径** ✓，
  取代条目 97 之前那个「补给/返航当独立桶相加」的错误百分比 ✗

### 97. **距离分项口径修复（含三处判断更正）**
- **分支**：`codex/rollout-baseline`；提交 `fa1a8dc`、`505c7a0`
- **文件**：`coverage_env/env/environment.py`（`info` 分项字段）、
  `coverage_env/rl/evaluation/structure_diff.py`（`resupply_steps` 去重 + `final_return`）、
  新增 `coverage_env/tests/test_distance_accounting.py`（3 项）、
  `coverage_env/tests/test_structure_diff_accounting.py`（1 项）
- **缺陷**：`info["path_length"]` / `info["path"]` **只含块内执行段** ✗，
  补给往返与最终返航不计入 ✗ ⇒ 任何「把逐 step 距离相加」的分析都无法闭合到
  `summary["total_distance"]`（实测差 **1,210–1,969 m** ✗）
- **修复（不动 reward / total_distance）**：
  1. 每步 `info` 新增 `coverage_only_distance` / `transit_distance` /
     `resupply_or_return_distance`
  2. 返航与补给分支把对应距离/路径并入 `info`
  3. `structure_diff` 的 `resupply_steps` 只累加真正的 depot 段（此前用整步长度 ✗，
     与 `coverage`/`transit` **重复计数** ✗）
- **恒等式测试（4 项，全部通过）**：
  `Σ path_length == total_distance` ✓；
  `Σ coverage + transit + legs == total_distance` ✓；
  `reward` 仍与 `total_distance` 一致（证明训练信号未被改动）✓；
  `structure_diff` 的 `coverage + transit == total` ✓
- **三处判断更正（如实记录）**：
  1. ❌ 我说过「训练奖励漏掉 10.8% 的成本」✗ —— **错** ✗
     代码在 `finalize_episode` 与 `_attempt_auto_resupply` 两处都对返航调用了
     `calculate_reward` ✓；实测 `-reward*A/scale == total_distance`（差 +0.0）✓
  2. ❌ 我说过「门选择遗憾审计不可靠、漏掉门的主要代价」✗ —— **错** ✗
     `path_length` **本来就包含到入口的转场**（实测 452 m 已在内）✓ ⇒ **审计有效** ✓
  3. ❌ 我说过「成本结构作废、要全部重测」✗ —— **过度** ✗
     受影响的只有「把逐 step 距离相加」的口径 ✓；各分量本身在每个 step 上是正确的 ✓
- **旧口径的另一处错误**：此前报告的「覆盖 58% / 转场 24% / 补给 11% / 返航 7%」✗
  把**补给与返航当成了独立桶相加** ✗ —— 它们与覆盖/转场**有重叠** ✗
- **重算后的成本结构（5 地块测试集，20 实例，四项**真正闭合** ✓）**：

  | 项 | NN | PPO (ckpt42) |
  | --- | --- | --- |
  | 覆盖块内 | 114,801 m（51.7%）| 114,137 m（52.0%）|
  | 到入口转场 | 68,057 m（30.7%）| 69,715 m（31.8%）|
  | 补给往返 | 28,040 m（12.6%）| **25,816 m（11.8%）** |
  | 最终返航 | 11,024 m（5.0%）| **9,759 m（4.4%）** |
  | **四项之和** | **221,923 m（差 +0.0 ✓）** | **219,427 m（差 +0.0 ✓）** |
  | 访问次数 | 9.05 | **8.80** |

  ⇒ **PPO 的节省主要来自减少补给往返（−2,224 m）与返航（−1,265 m）** ✓，
  覆盖与转场两项**略增** ✗（合计 +993 m）✓
- **测试**：全套 201 项，仅剩 2 个改动前即存在的失败 ✓
- **回滚方法**：`git revert fa1a8dc 505c7a0`

### 96. 优势基线替换实验：3 种子复验**不支持**替换默认基线
- **问题**：同一 PPO 框架内，**贪心 rollout 基线能否替代 critic 基线**？
- **设计（严格单变量）**：两组同用轨迹级广播 ✓、同 init ✓、同种子 ✓、同 rollout ✓、
  同优化器 ✓、同 clip ✓、同 γ=1 ✓、同 20 个 sealed 评估实例 ✓；
  唯一差异是**基线来源** ✓。critic 的价值损失两组同样训练 ✓
- **四个策略的命名**：`A_GAE`（默认，逐步优势）/ `A_broadcastV`（广播 + V(s₀)）/
  `A_broadcastNN`（广播 + 最近邻回报）/ `NN heuristic`（启发式本身，非训练策略）✓
- **结果（3 种子 × 20 实例，按实例聚类 CI）**：

  | 对比 | 逐种子 | 三种子均值 | 聚类 95% CI | 实例胜/20 |
  | --- | --- | --- | --- | --- |
  | `A_broadcastV` vs `NN heuristic` | +0.232 / +0.207 / +0.411 | **+0.283** | [+0.044, +0.521] ✓ | 15 |
  | `A_broadcastNN` vs `NN heuristic` | +0.317 / +0.422 / +0.364 | **+0.368** | [+0.129, +0.602] ✓ | 15 |
  | **`A_broadcastNN` vs `A_broadcastV`** | +0.086 / +0.215 / **−0.047** | **+0.084** | **[−0.037, +0.217]** ✗ | **8** |
  | `A_GAE`(seed42) vs `NN heuristic`（参照）| — | **+0.431** | — | — |

- **结论（限定）**：
  1. 两种广播基线都**优于最近邻启发式** ✓（CI 不含 0 ✓）
  2. **未检测到**「最近邻回报基线」优于「V(s₀) 基线」✗ —— 均值 +0.084 方向为正，
     但 **CI 跨 0** ✗、**实例胜率 8/20** ✗、**seed 44 为负** ✗
  3. `A_GAE` 在**本表只有 seed 42 的参照值** ✓（+0.431 ✓）⇒ 只能说「在该参照中最好」✓；
     断言 GAE **跨种子稳定**优于两种广播基线需要同条件同批实例的直接配对 ✗（未做）✓
  4. 结论**只适用于轨迹级广播设置** ✓，不涉及默认 GAE 中的 critic ✓
- **单种子 pilot 的处理**：seed 42 的 +0.095（CI 不含 0 ✓）**未在 43/44 上复现为显著** ✗，
  已按约定标注为 pilot ✓（`SEED42_PILOT_NOTICE.md` ✓）并保留原始记录 ✓
- **过程记录**：本轮另修 4 个实现问题（`_record_nn_baseline` 位置 ✗、缺 `nn_baselines` ✗、
  `device` ✗、**钩子每步触发导致 18 min/update** ✗ → 改为仅 `env_done` ✓，约 9× 加速 ✓）
- **局限**：3 种子 ✓ 但仅 20 updates ✗；20 个实例 ✗；未做等效性检验 ✗（只能说「未检测到」✓）
- **回滚方法**：`git revert <本提交 SHA>`。

### 95. 优势基线替换实验（控制组完成，实验组因超时未完成）
- **问题**：同一 PPO 框架内，**贪心 rollout 基线能否替代 critic 基线**？
- **设计（严格单变量）**：两组同用轨迹级广播优势、同 init / 种子 / rollout / 优化器 /
  clip / γ=1 / 评估集 ✓；唯一差异是基线来源 ✓
  - 控制组 `broadcast_critic`：轨迹回报 − **V(s₀)** ✓
  - 实验组 `broadcast_nn`：轨迹回报 − **最近邻回报** ✓
  - critic 的辅助价值损失两组**同样训练** ✓
  - 奖励为负成本 ⇒ 更便宜的轨迹得到**正优势** ✓
- **测试（+3 项，共 7 项通过）**：`nn_baselines` 初始为空 ✓；
  **两种基线给出不同优势** ✓（critic `[11,11,6,6]` vs nn `[1,1,1,1]` ✓）；缺基线抛错 ✓
- **本轮修掉的 4 个实现问题**：
  1. `_record_nn_baseline` 放在 `if __name__ == "__main__"` 之后 ✗ → 移入类内 ✓
  2. `PPOAgent` 缺 `nn_baselines` ✗ → `__init__` 初始化 ✓
  3. `device` 应为 `self.device` ✓
  4. **钩子挂在 `reset() if env_done else next_state` 之后 ⇒ 每步都跑一次完整 NN rollout** ✗
     实测 **18 min/update** ✗ → 改为**仅 `env_done` 时**记录 ✓
- **运行状态**：控制组**完成** ✓（2,498 s ✓，`adv=broadcast_critic` ✓，checkpoint ✓）；
  实验组**两次中断** ✗（缺属性 8 s ✗；修好后 **605/620 被 90 min 超时杀死** ✗，
  且 `--checkpoint-every 10` ⇒ **无 checkpoint 落盘** ✗）
- **结论**：**本轮无基线对比结论** ✗
- **回滚方法**：`git revert <本提交 SHA>`。

### 93. 训练信号三组单变量消融：批内中心化、优势粒度（GAE vs 轨迹广播）
- **分支**：`codex/rollout-baseline`
- **文件**：`coverage_env/rl/ppo/ppo.py`（新增 `advantage_mode`）、
  `coverage_env/rl/trainer/rollout_baseline.py`（新增 `center_advantage`、逐 episode
  优势/成本/梯度范数日志）、`coverage_env/tests/test_advantage_broadcast.py`、
  `coverage_env/tests/test_rollout_baseline.py`。
- **默认行为不变** ✓：`advantage_mode="gae"`、`center_advantage=False`，既有 PPO 语义未改 ✓
- **统计口径修正（重要）**：此前把「60 个实例-种子对」当作独立样本 ✗，
  按**实例聚类**后（20 个独立实例 ✓）结论改变：

  | 对比 | 行级 CI（错误）| **聚类 CI（正确）** |
  | --- | --- | --- |
  | A vs NN | [+0.236,+0.559] | **[+0.145,+0.646]** ✓ 仍显著 |
  | B vs NN | [+0.013,+0.391] | **[−0.054,+0.451]** ✗ **变为不显著** |

- **消融一：批内均值中心化**（B 组，seed 42，8 episode/update，20 updates）
  - 信号层面：正优势比例 **21% → 52%** ✓（原优势均值 −0.51 ✓ 确为系统性偏移 ✓）
  - 结果层面：Bc vs B = **−0.043**（CI [−0.325,+0.228] ✓ 含 0 ✓）⇒ **无可检测收益** ✗
  - promotion 仍 **0/2** 通过 ✗
- **消融二：优势粒度**（PPO 框架内，仅 `advantage_mode` 不同，2 种子，20 updates）
  - GAE vs NN：**+0.414**，实例级 CI [+0.166,+0.663] ✓，14/20 ✓
  - broadcast vs NN：**+0.422**，CI [+0.183,+0.662] ✓，15/20 ✓
  - **broadcast vs GAE：+0.008，CI [−0.062,+0.089]** ✗ ⇒ **未检测到优势粒度带来的收益** ✗
  - 注：CI 宽约 ±0.08 ✓ ⇒ 只能称「差异很小」✓，**不能正式称"等效"** ✗
    （等效性需要预先定义等效界限 + 等效性检验 ✓）
- **梯度方差诊断**：40 条 episode 的优势 sd 0.67 ✓（配对相关性 r=0.949 ✓，
  相比未配对的 2.08 降低约 68% ✓）；梯度范数 10.9–24.4 ✓（每步都被 clip 到 1.0 ✓）
  —— 但这**不足以**断定梯度方差不再是瓶颈 ✓，需另测跨 batch 更新方向稳定性 ✓
- **测试**：`test_advantage_broadcast`（2 项）+ `test_rollout_baseline`（12 项）全部通过 ✓
- **回滚方法**：`git revert <本提交 SHA>`。

# 修改日志（Change Log）

本项目已纳入 git 仓库（`https://github.com/lqy7333-del/graph-uav-cpp.git`），本文件仍保留作为代码变更的可读说明。条目按时间倒序（最新在上）。
每次修改请追加一节，写明：**文件 / 变更（旧→新）/ 原因 / 回滚方法**。

---

## 2026-10-24
## 2026-10-24

### 92. 新增 REINFORCE + 冻结贪心 rollout baseline 训练器（实验代码，未改变 PPO 语义）
- **分支**：`codex/rollout-baseline`
- **文件**：新增 `coverage_env/rl/trainer/rollout_baseline.py`、
  `coverage_env/tests/test_rollout_baseline.py`。
- **动机**：PPO 的 critic 在「回报被一段长且近似恒定的距离主导」时给出的优势很噪声，
  演员可能原地不动而 critic 却解释得很好（EV 高）✓ 借鉴 Kool 等人的做法，
  用**同一实例**上的冻结贪心 rollout 估计 baseline ✓
- **实现要点**：
  1. `_assert_unit_gamma` **强制 gamma == 1.0** ✓ —— 代码默认是 **0.99** ✗，
     若不显式断言，会静默改变方法 ✗
  2. **同实例配对**：采样轨迹与 baseline 轨迹用 `_build_instance(config, n, seed)`
     各自构建，同 seed ⇒ 同一布局 ✓（有测试 ✓）
  3. `advantage = cost_sample - cost_baseline` 以**正数为好** ✓，
     `loss = -advantage * sum_t(log_prob_t)` ✓
  4. baseline 由 `copy.deepcopy` 建立并 `requires_grad_(False)` ✓，
     只在 `promotion_check` 的**配对显著性检验**（t > 2 且均值 > 0）通过时更新 ✓
  5. 不使用 Critic/GAE 产生优势 ✓
- **测试（9 项，全部通过）**：
  1. 传入默认 0.99 必须报错 ✓
  2. 显式 0.99 必须报错 ✓
  3. 1.0 通过 ✓
  4. 更便宜的采样 ⇒ 优势为正 ✓
  5. 无 baseline ⇒ 优势为 0 ✓
  6. **同 seed 两次构建实例完全一致**（同地块 ✓）
  7. 不同 seed 的实例不同 ✓
  8. baseline 参数不参与梯度、且不与策略共享层 ✓
  9. 样本不足时不得提升 baseline ✓
- **未改动**：GNN / Action Embedding / Hierarchical Decoder / 动作语义 / workload /
  自动补给 / Executor / Environment 动力学 / reward / gamma / 实例分布 ✓
- **回滚方法**：`git revert <本提交 SHA>`。

## 2026-10-24

### 91. 修正 frontier 分组键：从「根动作地块」改为「(父状态上下文 × 候选地块)」
- **文件**：`coverage_env/rl/evaluation/beam_oracle.py`（`select_beam` 重写 + 新增
  `sibling_state_count`）、`coverage_env/tests/test_beam_select_diverse.py`（+2 项测试）。
- **为什么要改**：条目 90 按「根动作的 `field_id`」分组 ✗ —— 这不能保证
  **同一状态**下保留不同地块的候选 ✗：frontier 里的节点可能来自**不同父状态**，
  「最近动作地块相同」不代表它们是可比的兄弟动作 ✗
- **正确规则**：标签只在**同一状态内**可比 ✓ ⇒ 分组键必须是
  **`(父状态 context id, 候选动作所属 field)`** ✓
  - context id 由 trace path 提供（`trace_path[-1][0]` 即动作被展开时所处的状态 ✓）
  - 非 trace 模式下退回按 field 分组 ✓
- **测试（+2 项，共 6 项）**：
  1. **同一最近地块但不同父状态的节点不得被当作兄弟** ✓
  2. `sibling_state_count` 只统计「子节点覆盖多个地块」的父状态 ✓
- **小规模验证（2 实例 × beam 4/8，5 地块，600 s 预算）**：

  | seed | beam | 耗时 | 可排序状态 | **其中多地块** | pair | **跨地块 pair** | **完整后缀率** |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 5000 | 4 | 128 s | 7 | **3** | 115 | 3 | **7.2%** |
  | 5000 | 8 | 253 s | 15 | **6** | 231 | 6 | 7.6% |
  | 5001 | 4 | 99 s | 7 | **3** | 115 | 3 | 6.3% |
  | 5001 | 8 | 192 s | 15 | **6** | 231 | 6 | 6.6% |

  - 多地块可排序状态：**1 → 3（beam=4）/ 6（beam=8）** ✓ 规则生效
  - 但**跨地块 pair 只有 3–6 个/实例** ✗，**完整后缀率仅 6–8%** ✗
  - 权重未变化 ✓
- **判定：未达扩大 pilot 的标准** ✗（建议标准：多地块状态 ≥3 ✓、跨地块 pair ≥10 ✗、
  完整后缀率 ≥15% ✗）⇒ **正式预训练继续暂缓** ✓
- **下一步建议**：在少量选定状态上**定向扩展候选**（而非整体加大 beam）✓

### 90. frontier 地块多样性保留（仅 cost-to-go trace 模式启用） frontier 地块多样性保留（仅 cost-to-go trace 模式启用）
- **文件**：`coverage_env/rl/evaluation/beam_oracle.py`（新增 `select_beam` 与
  `diverse_frontier` 参数）、`coverage_env/rl/trainer/cost_to_go_ranking.py`
  （collector 传 `diverse_frontier=True`）、新增
  `coverage_env/tests/test_beam_select_diverse.py`。
- **问题（seed 5000 根状态实 trace，使用 collector 的真实分支构造）**：

  | 事实 | 值 |
  | --- | --- |
  | 全部候选 / 可行 | 73 / 73 |
  | 各地块候选（可行）| field-1 16、field-2 16、field-3 9、field-4 16、field-5 16 |
  | **collector 根分支（`diverse_fields=True`）** | **覆盖全部 5 个地块** ✓（分布 1/2/2/2/1）|
  | 第一层 8 个分支 reward | field-3 −2.12/−2.13、field-1 −2.30、field-4 −2.63/−2.70、field-2 −3.92/−4.03、field-5 −4.46 |
  | **beam=4 截断后** | **field-3 ×2、field-1、field-4（3 个地块）** ✗ |
  | 根状态最终已标注 | **2 个动作，全部 field-3** ✗ ⇒ **跨地块 pair = 0** ✗ |
  | 完成路径 | 32 条，首动作全部 field-3 ✗ |

  ⇒ **分支构造是正确的** ✓（`diverse_fields=True` 已覆盖 5 块）；
  ⇒ 瓶颈是 **frontier survivor diversity** ✗ —— beam 截断后不再按地块保留，
  深层再被逐步淘汰，最终只有 1 个地块能产出完整后缀成本 ✗
- **修复**：新增 `select_beam(frontier, beam, *, diverse_frontier=False)` ——
  启用时**先按根动作的 `field_id` 保留每块地的最佳节点**，再用剩余 beam 名额
  按累计 reward 填充 ✓；**默认 `False`，普通 `beam_search` 行为不变** ✓
  仅 cost-to-go trace 模式（collector）启用 ✓
- **测试（4 项新增）**：
  1. 默认仍按纯 reward 排序 ✓
  2. **5 个可行地块、branches 覆盖 5 块时，首层 beam 不被单一地块的门组合占满** ✓
  3. 地块数少于 beam 时，剩余名额按 reward 填充 ✓
  4. `beam_search` 的 `diverse_frontier` 默认必须为 `False`（保证兼容）✓
- **定向测试**：`test_beam_select_diverse`（4 项）+
  `test_cost_to_go_oracle` / `test_cost_to_go_ranking` / `test_graph_builder`（15 项）全部通过 ✓
- **回滚方法**：`git revert <本提交 SHA>`。


### 90. 单次束搜索回收多状态 cost-to-go 标签，避免逐候选重复完整搜索
- **修改文件**：`coverage_env/rl/evaluation/beam_oracle.py`、`coverage_env/rl/trainer/cost_to_go_ranking.py`、`coverage_env/rl/trainer/__init__.py`、`coverage_env/tests/test_cost_to_go_oracle.py`。
- **旧 → 新**：每个 `(state, action)` 都从该动作后独立运行完整束搜索 → 一次 episode 束搜索记录展开树；对每条找到的完整路径，把终局累计距离减去决策状态累计距离，回传给路径上的 state-action。相同 state-action 聚合已找到完整后缀中的最小距离。
- **标签语义**：只有搜索找到完整后缀的动作才有成本；未展开、被分支裁剪、没有完整后缀的动作保持 `None`，不伪装成高成本。成对排序只对同一状态下至少两个已标注且成本不同的动作有效；单条最优轨迹自身不足以构成 pair。
- **全局候选覆盖**：cost-to-go trace 默认跨地块均匀抽取首批分支，再轮流加入替代边界组合；普通 `beam_search` 默认仍用原 nearest-first 行为，保持已有调用兼容。
- **新增接口**：`collect_beam_cost_to_go_examples(environment, policy, ...)` 返回搜索结果、带标签的中间状态样本和诊断统计，包括完成路径数、标签状态数、可排序状态数、pair 数和每状态已标注地块。
- **验证边界**：标签是限时束搜索实际找到的完整解成本，不代表全局最优；单次搜索是否产出足够的可比较标签，需先在训练工作站做小规模 pilot。本机只跑代码测试，不启动训练。
- **回滚**：`git revert <本条对应提交>`。

## 2026-10-23

### 89. 为当前空间动作增加真实环境 cost-to-go 教师与成对排序接口（本次未运行训练）
- **新增文件**：
  - `coverage_env/rl/evaluation/cost_to_go_oracle.py`：对每个候选 `(field, entry, exit)` 在独立环境副本上执行真实 `step()`，再从后继状态做限时束搜索；以总飞行距离增量作为 cost-to-go 标签。
  - `coverage_env/rl/trainer/cost_to_go_ranking.py`：保存状态/图/候选集/可行掩码/搜索标签，并提供归一化成对排序损失和显式单样本更新接口。
  - `coverage_env/tests/test_cost_to_go_oracle.py`、`coverage_env/tests/test_cost_to_go_ranking.py`：覆盖状态隔离、后继状态搜索、终止动作、未知标签和排序梯度方向。
- **修改文件**：`coverage_env/rl/evaluation/beam_oracle.py` 增加 `reset` 参数；默认仍重置环境以保持原完整任务搜索行为，`reset=False` 时可从精确的中间状态继续搜索。
- **旧 → 新**：策略只能根据当前网络分数自行学习全局后果 → 可用相同当前状态下候选动作的真实后续任务距离构造排序监督；未知搜索结果保留为未知，不伪装成不可行或高成本。
- **设计边界**：动作仍为 `(field, entry boundary, exit boundary)`，没有新增返航动作，也没有改变 PPO、GNN、奖励或环境执行逻辑。每个候选动作都运行独立限时搜索，接口默认最多抽取 16 个可行动作，调用方可调整；该方法提供“搜索找到的最好完整解”标签，不声称全局最优。
- **验证**：只运行定向单元测试，不执行策略训练或 PPO episode。
- **回滚**：`git revert <本条对应提交>`。

### 88. 方案 B 续跑到 600 轮：**与无前瞻的 v14@800 完全持平（差 ≤0.10，均在噪声内）**
- **运行**：`run_v15_lookahead` 200 → 600 轮（恒定 LR 1e-4、`entropy_coef=0`）
- **最终配对验证（10 实例/档，策略 − 两行规则）**：

  | ckpt | n=5 | n=10 | n=20 |
  | --- | --- | --- | --- |
  | **v15@600（有前瞻）** | **+0.40 ± 0.51** | **−0.21 ± 0.35** | **+0.10 ± 0.54** |
  | v14@800（无前瞻） | +0.35 ± 0.34 | −0.11 ± 0.15 | +0.10 ± 0.41 |
  | v14@500（无前瞻） | −0.05 ± 0.55 | −0.60 ± 0.40 | −0.14 ± 0.39 |

  **逐档差（v15@600 − v14@800）：+0.05 / −0.10 / 0.00** ⇒ **完全在噪声内** ✗
- **判据**：配对 > +0.5 ⇒ **仅 n=5 边缘（+0.40 ± 0.51，CI 含 0）** ✗；
  束搜索差距 < 3% ⇒ 未达（策略仍 ≈ 规则 ⇒ ~5.6%）✗
- **结论：方案 B（前瞻输入）在等算力下没有可测量的改善** ✗
  - 它**没有变差** ✓（n=5 略好、n=10 略差、n=20 持平）
  - 但**没有达到判据** ✗
  - 一个弱信号：v15 用 600 轮达到 v14 用 800 轮的水平（少 200 轮 ✓），
    但差值在噪声内，不足以称为收益 ✓
- **对照的局限（诚实记录）**：
  1. v15 的余弦段是 200 轮、v14 是 300 轮 ⇒ 严格对齐的是 `v15@600` vs `v14@700`，
     而 **`v14@700` 从未做配对验证** ✗
  2. 改特征维度前**没有先记录 v14@200 的基线** ⇒ 旧 checkpoint 无法加载，
     同轮数对照永久缺失 ✗
- **对机制的解释**：条目 86 的机制（顺序 → workload 切分 → 覆盖总量）**仍然成立** ✓
  （束搜索的 5.6–12.8% 是实测 ✓），但**把它变成显式特征**并没有让策略学会 ✗
  ⇒ 结论不是「机制错了」，而是「**把后果写成特征**不足以让端到端策略学会规划」✗
- **下一步的本方向（若继续）**：不再加特征，而是**改变动作粒度** ——
  让策略一次决策「一整段出行」（去哪几块、在哪儿回补给），
  而束搜索的解正好是这样的结构 ✓

### 87. 方案 B（前瞻输入）200 轮结果：**等算力下没有改善；且缺同轮数对照** 方案 B（前瞻输入）200 轮结果：**等算力下没有改善；且缺同轮数对照**
- **实现**：field 7→10、boundary 4→5、uav 9→11 维前瞻特征（条目 86 的机制）
- **训练**（200 轮，4 个检查点）：

  | block | balanced | EV | 熵 |
  | --- | --- | --- | --- |
  | u1-25 | −23.83 | +0.638 | 4.556 |
  | u101-125 | −22.80 | +0.919 | 3.588 |
  | u176-200 | **−22.49** | **+0.959** | **3.216** |

  **与不加前瞻的 v14 在同样 200 轮时对比：v14 u151-200 = −22.41，v15 = −22.49**
  ⇒ **采样口径上完全持平** ✗
- **配对验证（10 实例/档，策略 − 两行规则）**：

  | n | v15@200 | v14@500（参照） |
  | --- | --- | --- |
  | 5 | −0.08 ± 0.66 | −0.05 ± 0.55 |
  | 10 | **−1.25 ± 0.47** | −0.60 ± 0.40 |
  | 20 | **−1.05 ± 0.64** | −0.14 ± 0.39 |

  **比规则差，且转场明显变大**（6,482 / 13,916 m vs v14@500 的 5,386 / 11,248 m）✗
- **⚠️ 流程失误（必须记录）**：我在改特征维度**之前**没有记录 v14@200 的配对验证，
  而改完维度后**旧 checkpoint 无法加载**（`size mismatch: [128,7] vs [128,10]`）✗
  ⇒ **无法做同轮数的公平对照** ✗
  ⇒ 上面的「v14@500」不是等价对照（500 vs 200 轮）✗
- **判据结果**：
  | 判据 | 结果 |
  | --- | --- |
  | 配对 > +0.5 | **未达成**（−0.08 / −1.25 / −1.05）✗ |
  | 束搜索差距 < 3% | **未达成**（仍未测，但策略≈规则 ⇒ ~5.6%）✗ |
  | 访问次数接近束搜索解 | 未测 |
  | 覆盖率 / 完成率 | ✓（99.7–100%，10/10）|
- **结论**：**B 在当前证据下没有带来改善** ✗，但**现有对照不充分** ✗ ——
  要么续跑到与 v14 同轮数（~600，约 8 h）再比，要么接受「未验证」的结论 ✓

### 86. 结构差异分析：**改进来自「访问结构」，不是「排序」也不是「门」** 结构差异分析：**改进来自「访问结构」，不是「排序」也不是「门」**
- **文件**：新增 `coverage_env/rl/evaluation/structure_diff.py`。
- **做法**：把规则解与束搜索解都逐访问分解（访问次数、补给次数、覆盖/转场/补给步距离、跳步统计）
- **结果（n=5，3 个实例）**：

  | seed | 谁的 | 访问 | 补给 | 覆盖 m | 转场 m | 补给步 m | 均跳 m | 总 m |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 1000 | 规则 | 10 | 2 | 6,954 | 1,080 | 208 | 108 | 9,479 |
  | 1000 | 束搜 | **9** | 2 | **5,749** | 1,117 | 392 | 124 | **8,270** |
  | | **差** | **−1** | 0 | **−1,204** | +37 | +184 | +16 | **−12.8%** |
  | 1001 | 规则 | 9 | 3 | 8,973 | 1,313 | 1,547 | 146 | 13,067 |
  | 1001 | 束搜 | **10** | 3 | 8,822 | 1,558 | **1,085** | 156 | 13,057 |
  | | **差** | +1 | 0 | −151 | +245 | **−462** | +10 | −0.1% |
  | 1002 | 规则 | 10 | 4 | 9,345 | 1,424 | 2,620 | 142 | 13,265 |
  | 1002 | 束搜 | **11** | 4 | 9,484 | **1,172** | **1,922** | 107 | 12,736 |
  | | **差** | +1 | 0 | +139 | **−252** | **−698** | −35 | −4.0% |

- **三条结论**：
  1. **改进不是单一杠杆** ✓ —— 三个实例分别主要来自**覆盖**（−1,204 m）、
     **补给步**（−462 / −698 m）、**转场**（−252 m）
  2. **访问次数变了**（9/10/11 vs 9/10）✓ —— 束搜索用的是**不同的出行结构** ✓
  3. **平均跳步基本不变**（107–156 vs 108–146）✗ —— 所以**不是「把顺序排得更好」** ✗
- **关键机制（新认识）**：
  > **顺序决定了「每次覆盖多少」** ✓ —— 载荷耗尽时「下一个去哪个地块」决定了
  > 各地块的残留量 ✗ ⇒ **workload 的切分是顺序的副产品** ✓
  > ⇒ **覆盖距离（占总成本 58%）并不只由门决定** ✗ —— 它同时被顺序间接控制 ✓
  > 而这一条**被之前的门审计漏掉了**（审计时固定了访问）✗
- **所以策略该学的东西是**：**出行结构**（几次访问、每次覆盖谁、在哪里返回补给）✓
  —— 这是**真·非近视决策** ✓，正是 800 轮训练没有学到的东西 ✗

### 85. **决定性发现：束搜索证明「两行规则」不是最优，差距 ≥5.6%（最高 12.8%）** **决定性发现：束搜索证明「两行规则」不是最优，差距 ≥5.6%（最高 12.8%）**
- **文件**：新增 `coverage_env/rl/evaluation/beam_oracle.py`。
- **做法**：以**真实环境为代价神谕**的束搜索 —— 每个节点是 `deepcopy` 出来的环境分支，
  每次扩展是一次真实的 `env.step` ✓ ⇒ **找到的解必然可行** ✓
  （这正是之前「加法模型」缺的性质 ✗：它报告 41% 却在真实环境里重放失败 ✗）
- **结果（n=5，束宽 6、分支 12，每次约 600 次评估 / 40 秒）**：

  | seed | 两行规则 | **束搜索最优** | 改进 |
  | --- | --- | --- | --- |
  | 1000 | 9,400 m | **8,201 m** | **−12.8%** ✓ |
  | 1001 | 13,171 m | 13,162 m | −0.1% |
  | 1002 | 13,181 m | **12,656 m** | **−4.0%** ✓ |
  | 1003 | 11,157 m | **10,517 m** | **−5.7%** ✓ |
  | 平均 | | | **−5.6%** ✓ |

- **这是「存在更好的可行解」的直接证据** ✓ —— 比任何下界或局部搜索都强 ✓
  ⇒ **两行规则不是最优** ✗，**真实差距 ≥5.6%（最高 12.8%）** ✓
- **由此修正的三条结论**：

  | 之前的说法 | 修正 |
  | --- | --- |
  | 「局部搜索只有 0–3%，规则已接近最优」 | ❌ **错** —— 局部算子太弱 ✗；束搜索 40 秒就找到 12.8% ✗ |
  | 「本任务对 RL 已饱和」 | ❌ **错** —— 至少还有 5.6% 的结构性空间 ✓ |
  | 「精确模型的 15–25% 不可信」 | ⚠️ **方向是对的** ✓ —— 5.6% 是下界，束再大可能逼近那个区间 ✓ |
- **同时说明策略的位置**：策略与规则持平 ⇒ **策略也在这 5.6–12.8% 之上** ✗
  ⇒ 之前 800 轮训练**没有学到这些结构性改进** ✗
- **为什么束搜索能、局部搜索不能**：改进需要「换一种访问结构」（访问次数、地块-门组合的
  重排），局部算子（反转/交换/relocate/换门）从规则的解出发到不了 ✗
- **下一步**：加大束宽/分支 + 多实例，得到更紧的下界；并检查束搜索的解与规则的**结构差异**
  （访问次数、块间跳转模式），看它学到的是哪一类改进 ✓

### 84. n=3 精确求解（加法模型）：**暗示空间可能有 15–25%，局部搜索的 0–3% 不可信** n=3 精确求解（加法模型）：**暗示空间可能有 15–25%，局部搜索的 0–3% 不可信**
- **文件**：新增 `coverage_env/rl/evaluation/exact_small.py`。
- **做法**：把一次访问的成本分解为
  `地块内成本(块, 进, 出)`（只依赖两条边）+ `转场(出ᵢ → 进ⱼ)`（只依赖两点）✓
  ⇒ 固定顺序后，门的选法是短链 ⇒ **对 (访问序号, 门) 做动态规划** ✓，再枚举 3! 个顺序 ✓
  ⇒ 在**该加法模型内**得到精确最优 ✓
- **结果（n=3，3 个实例）**：

  | seed | 模型最优 | 规则 | 规则超出 | 重放验算 |
  | --- | --- | --- | --- | --- |
  | 1000 | 4,943 m | 7,241 m | **46.5%** | **失败（nan）** |
  | 1001 | 4,101 m | 5,016 m | **22.3%** | **失败** |
  | 1002 | 5,243 m | 8,157 m | **55.6%** | **失败** |
  | 平均 | | | **41.5%** | |

- **⚠️ 这个数字不能直接采信**：模型**漏掉了补给往返**（n=3 需 ~2.9 次装载 ⇒ 2 次补给，
  约 1,200 m）✗，也用了**全覆盖**而非环境实际执行的载荷分数 ✗
  ⇒ 而且模型最优解**在真实仿真里重放失败**（`nan`）✗ ⇒ 说明门/顺序在真实约束下不可行 ✓
- **但把补给粗加回去后**（+~1,200 m）：
  | seed | 模型+补给 | 规则 | 差 |
  | --- | --- | --- | --- |
  | 1000 | ~6,143 m | 7,241 m | **+18%** |
  | 1001 | ~5,301 m | 5,016 m | **−5%** |
  | 1002 | ~6,443 m | 8,157 m | **+27%** |

  ⇒ 真实空间**可能在 15–25% 量级** ✗ —— 与局部搜索给出的 **0–3%** 相差一个数量级 ✗
- **结论（关键修正）**：
  > **局部搜索的 0–3% 不可信** ✗ —— 它用的是局部算子（反转/交换/换门/relocate），
  > 无法到达「换一种结构性不同的顺序 + 门组合」✗
  > 用户的怀疑成立：**不能据此断言「没有优化空间」** ✓
- **要真正定论，需要**：把载荷/补给/能量流一并建模的 **MILP**（或分支定界），
  而不是加法分解 ✗

### 83. **下界无效性修正**：质心 MST 不是合法下界；修正后下界太松，无法判定 **下界无效性修正**：质心 MST 不是合法下界；修正后下界太松，无法判定
- **文件**：`coverage_env/rl/evaluation/instance_bound.py` 的结论需按本条修正。
- **问题**：条目 81 用「最小生成树（**质心** 为节点）」作为转场的下界。
  但轨迹是**从边界到边界**穿行地块的 ✓ ⇒ 两地块之间的最小行驶距离是**边界间距** ✓，
  而边界间距 **≤ 质心间距** ✗ ⇒ **质心 MST 大于真实最小值，不能作为下界** ✗
- **实测差别（n=5）**：

  | seed | 质心 MST | **边界 MST** | 差 | 质心下界 | **边界下界（合法）** |
  | --- | --- | --- | --- | --- | --- |
  | 1000 | 869 m | **308 m** | −561 m | 5,242 m | **4,681 m** |
  | 1001 | 1,105 m | **513 m** | −592 m | 7,475 m | **6,883 m** |
  | 1002 | 823 m | **202 m** | −621 m | 7,620 m | **6,999 m** |

- **修正后的差距**：启发式 9,400 / 13,171 / 13,181 m 相对**合法**下界
  4,681 / 6,883 / 6,999 m ⇒ 高出 **~88–101%** ✗
  ⇒ **这个下界极松**（忽略了往返耕作的固有开销、门的代价、补给细节），
  **无法用来判定「还有多少空间」** ✗
- **修正后的正确表述**：

  | 参照 | 对「距最优」的结论 | 可信度 |
  | --- | --- | --- |
  | 局部搜索（含 relocate/多起点）| **0–3%** ✓ | 中（受算子集限制）|
  | 解析下界 | 可达 **~90%** ✗ | **低**（太松，无法判定）|

  ⇒ **目前没有任何测量能证明「空间很小」或「空间很大」** ✗
  ⇒ 若要真正收口，只能在 **n=3–4 的极小实例上做精确求解**（顺序 × 门全枚举或 MILP）✓
- **对条目 81 的更正**：先前把 24% 当作「下界给的宽松上界」✗，实际那个下界本身不合法 ✗；
  换成合法下界后差距是 ~90%，更加无法定论 ✓

### 82. v14 训练到 800 轮：**收敛到两行规则的同一水平，未超过** v14 训练到 800 轮：**收敛到两行规则的同一水平，未超过**
- **运行**：`run_v14_tessellated`（300 轮 + 暂停于 410 + 从 400 续跑到 800 轮）
- **训练侧（恢复段 401–800，全程健康）**：

  | block | balanced | EV | 熵 |
  | --- | --- | --- | --- |
  | u401-440 | −22.29 | +0.967 | 2.993 |
  | u591-640 | −21.51 | +0.974 | 2.637 |
  | u691-740 | **−21.13** | +0.970 | 2.627 |
  | u741-790 | −21.17 | +0.967 | **2.361** |

  **balanced 再改善 +1.1，EV 0.97，熵仍在降** ✓
- **最终配对评估（10 实例/档，策略 − 两行规则）**：

  | ckpt | n=5 | n=10 | n=20 |
  | --- | --- | --- | --- |
  | ckpt_500 | −0.05 ± 0.55 | −0.60 ± 0.40 | −0.14 ± 0.39 |
  | **ckpt_800** | **+0.35 ± 0.34** | **−0.11 ± 0.15** | **+0.10 ± 0.41** |

  **n=5 略正、n=10 略负、n=20 持平 ⇒ 总体与两行规则持平** ✗
- **趋势**：300 → 800 轮，配对指标每档改善约 **+0.4**，但**渐近地停在零附近** ✓
  ⇒ **端到端 RL 追上了「最近地块 + 最近入口」，但没有超过** ✓
- **可靠性不变**：覆盖率 99.7–100%，20/20 完成，补给次数 2.9/6.4/13.3 与理论最少一致 ✓
- **对「还有多少空间」的当前答案**（条目 81）：
  局部搜索含 relocate/多起点 **0–3%** ✓；解析下界 **可达 24%** ✗（很松）
  ⇒ 真实最优夹在两者之间，**问题未被证伪** ✓，但**也未证明存在值得训练的空间** ✗

### 81. 决策空间审计 ②③：**加 relocate/多起点 + 小实例下界；两者把真实最优夹在一个宽区间里** 决策空间审计 ②③：**加 relocate/多起点 + 小实例下界；两者把真实最优夹在一个宽区间里**
- **文件**：`coverage_env/rl/evaluation/joint_search.py`（新增 relocate 算子与多起点）、
  新增 `coverage_env/rl/evaluation/instance_bound.py`。
- **训练已暂停**：v14 续跑在 **410/800** 处停止，检查点 `ckpt_update_400.pt`；
  恢复命令与配置已记入 `run_v14_tessellated/RUN_INFO.txt` ✓
- **① relocate + 多起点**：搜索算子从 {2-opt 反转, 交换, 换门} 扩展到
  **{+ 单访问 relocate}**，起点从 {策略, 启发式} 扩展到 **{+ 打乱顺序的多次重启}** ✓
  - 单次 relocate 扫描是 O(n²) 次全轨迹重放，n=5、4 个起点、2 轮扫描约需 **40 分钟**
    ⇒ 本轮未跑完，工具已就绪 ✓
- **② 小实例下界（n=5，3 个实例）**：下界 = 覆盖(`面积/幅宽`) + 转场(最小生成树) +
  补给(`(载次数−1) × 2 × depot 到最近地块`)

  | seed | 下界 | 启发式 | 策略 | 规则/下界 | 策略/下界 |
  | --- | --- | --- | --- | --- | --- |
  | 1000 | 7,240 m | 9,400 m | 8,903 m | **29.8%** | **23.0%** |
  | 1001 | 11,682 m | 13,171 m | 13,730 m | **12.7%** | **17.5%** |
  | 1002 | 10,075 m | 13,181 m | 12,965 m | **30.8%** | **28.7%** |
  | 平均 | | | | **24.5%** | **23.1%** |

- **结论：目前两个参照把真实最优夹在一个很宽的区间里，问题并未被证伪** ✗

  | 参照 | 对「距最优还差多少」的结论 |
  | --- | --- |
  | 局部搜索（含 relocate/多起点）| **0–3%** ✓ |
  | 解析下界 | **可达 24%** ✗（但下界很松：忽略了往返耕作的固有开销、门的代价、补给的细节）|

  ⇒ **真实最优在两者之间**；「这个任务没有优化空间」这个说法**证据不足** ✗
     —— 之前的结论应改写为：**「在当前实例与当前评测下，没有证明 RL 优于强贪心规则」** ✓
- **下一步（若要收口）**：在 n=3–4 的极小实例上做**精确求解**（顺序 × 门的全枚举，
  或 MILP 建模），才能把区间收窄到可判定 ✓；或把下界收紧（把往返耕作开销
  按实测的 +20% 计入、把门的代价用最小进出门距离计入）✓

### 80. 决策空间审计：**入口/出口这一维确实可控（13.5% 的差异），但近视规则只损失 1.8%** 决策空间审计：**入口/出口这一维确实可控（13.5% 的差异），但近视规则只损失 1.8%**
- **文件**：新增 `coverage_env/rl/evaluation/decision_audit.py`。
- **为什么做**：条目 79 的总结把「地块内覆盖距离占成本 58%」称为「局部成本，与排序无关」，
  并据此排除它 ✗ —— **这个推论是错的** ✗：
  「与访问顺序无关」**不等于**「没有优化空间」，entry/exit 本身就在动作里，是策略可控成本 ✓。
  只有**测量**才能说这块还剩多少 ✓。
- **做法**：固定地块、固定接近方向，**穷举该地块所有合法 (entry, exit) 组合**，
  用真实仿真记录每次的行驶距离（转场 + 地块内路径），再和「最近入口」这条规则比。
- **结果（n=10，3 个实例）**：

  | seed | 访问数 | 门组合/块 | 单次均值 | **最好−最差** | **规则 vs 最优门** |
  | --- | --- | --- | --- | --- | --- |
  | 9000 | 10 | 15.3 | 1,675 m | **16.5%** | **0.6%** |
  | 9001 | 10 | 18.9 | 2,132 m | **12.7%** | **2.7%** |
  | 9002 | 10 | 16.9 | 1,966 m | **11.2%** | **2.1%** |
  | 平均 | | | | **13.5%** | **1.8% ± 1.2%** |

- **两条结论**：
  1. **这一维确实可控** ✓ —— 同一块地换不同的门，行驶距离能差 **13.5%** ✗
     所以「局部成本 ≈ 固定成本」的说法是**错的** ✗（用户的批评成立 ✓）
  2. **但近视规则已经吃掉了其中 87%** ✓ —— 「最近入口」相对最优门只损失 **1.8%**
     ⇒ 可回收空间 ≈ 1.8% × 58% ≈ **1% 的总距离** ✓
- **与其它测量的一致性**：联合搜索从规则出发爬不动（0.00）、策略相对规则 −0.06~−0.90、
  多 UAV 分区差 3.2% —— 全部落在「总距离 ~0–3%」的同一个量级 ✓
- **结论的正确表述（修正条目 79）**：

  > **在当前生成的实例和评测下，没有证明 RL 优于强贪心规则** ✓
  > **这不等于覆盖调度问题本身没有优化空间** ✓
  > 具体到本实例族：门的维度有 13.5% 的差异，但因为「最近入口」近似最优，
  > **可回收空间只有约 1%** ✗

### 79. 多 UAV + makespan 的 gap 测量：**只有 3.2%，不值得为此训练** 多 UAV + makespan 的 gap 测量：**只有 3.2%，不值得为此训练**
- **文件**：新增 `coverage_env/rl/evaluation/multi_uav_gap.py`。
- **动机**：条目 78 显示单 UAV 场景下策略追平但超不过「最近地块 + 最近入口」。
  自然的下一步是换一个**近视规则处理不了**的目标。两个候选：
  1. **多 UAV + 总距离** —— 理论上按车分解（每车路径独立），只耦合「地块归属」，
     不构成新的非近视结构 ✗（我先前说多 UAV 天然非近视，这个说法是错的）
  2. **多 UAV + makespan（完工时间）** —— min–max 强耦合，近视规则不均衡，
     是真正的候选 ✓
- **做法**：不训练，直接量「近视规则 vs 搜索」的差距。
  - `route_length` 用真实仿真回放一个地块子集的行驶距离（同一套覆盖几何、同一套
    workload 精化），makespan = `max_i distance_i / speed`（各机并发）
  - 贪心分配 = 列表调度（谁先空出来，就去做离它最近的地块）
  - 搜索 = 在分配上做单地块迁移的局部搜索
- **结果（n=10，2 架 UAV，2 个实例）**：

  | seed | 单机耗时 | 贪心 makespan | 搜索 makespan | 差距 |
  | --- | --- | --- | --- | --- |
  | 9000 | 1458 s | 876 s | 819 s | **6.5%** |
  | 9001 | 1633 s | 937 s | 937 s | **0.0%** |
  | 平均 | | | | **3.2%** |

  **低于预设的 5% 阈值** ✗ ⇒ **不值得为 makespan 训练策略**
- **解读**：列表调度虽然只按时间均衡、不看几何，但在这个实例上它就是接近最优的
  —— 因为地块挤在一整块地里、门沿边界均匀分布，几何代价的差异本来就小 ✗
- **局限**：搜索是单地块迁移的局部搜索，可能陷在局部最优 ✗——所以 3.2% 是**下界**，
  真实空间可能略大 ✓。但离触发阈值（15%）差得很远 ✓
- **结论**：**这个任务族对本类 RL 已经饱和** —— 单 UAV 总距离、多 UAV 总距离、
  多 UAV makespan 三种设定下，近视规则的差距都在 ~0–3% ✗。
  要让 RL 有价值，需要**完全不同的结构**（截止时间、禁飞区、可自选补给时机），
  而不是继续加训练量或换车辆数 ✓

### 78. v14 评估：**策略追平两行规则但未超过；训练健康且仍未收敛** v14 评估：**策略追平两行规则但未超过；训练健康且仍未收敛**
- **运行**：`run_v14_tessellated`（真实化实例，300 轮，约 5.5 h）
  + `v14_eval`（配对验证 + 联合搜索）。
- **训练侧（全程健康）**：

  | block | balanced | EV | 熵 |
  | --- | --- | --- | --- |
  | u1-50 | −24.01 | +0.585 | 4.219 |
  | u151-200 | −22.41 | +0.962 | 3.486 |
  | u251-300 | **−21.60** | **+0.967** | **2.945** |

  **balanced 改善 +2.4，EV 0.967（历史最好），熵仍在下降** ✓
- **归一化熵（这次算对了）**：除以每一步真实的 `log|A|`，而不是随手取的 log(200)：
  ckpt_50 **95.2%** → ckpt_250 **70.3%**；地块层 89.7% → 61.1% ✓ 仍在降 ⇒ **未收敛** ✗
- **与两行规则的配对对比（10 实例/档）**：

  | n | 策略 | 规则 | 配对（策略 − 规则） | 判定 |
  | --- | --- | --- | --- | --- |
  | 5 | −18.62 | −18.68 | **−0.06 ± 0.59** | 持平 |
  | 10 | −21.28 | −20.38 | **−0.90 ± 0.53** | **显著更差** ✗ |
  | 20 | −20.68 | −20.62 | **−0.06 ± 0.37** | 持平 |

  **策略没有超过两行规则** ✗ —— 与 12 实例独立复核（+0.05 ± 0.25）一致 ✓
- **联合局部搜索（n=10，seed 2000，1 轮扫描）**：

  | 策略 | 从策略爬 | 两条规则 | 从规则爬 | 局部最优 | **可回收** |
  | --- | --- | --- | --- | --- | --- |
  | −18.74 | **−18.32** | −18.70 | −18.70 | −18.32 | **+0.42** |

  **搜索能把策略改进 +0.42** ✓ ⇒ 策略**不是**局部最优 ✗
  —— 这与旧实例（策略已是局部最优、爬不动 ✓）**性质不同**：
  **新实例上确实还有可回收空间** ✓
- **结论**：训练健康、未收敛、有可回收空间 ⇒ **值得继续训练** ✓
  （和 2000 轮那次「曲线在涨但策略不动」完全不同 ✗）

### 77. 田埂加宽到 8 m；形状分布调到「四边形为主 + 少量三角形/五边形」 田埂加宽到 8 m；形状分布调到「四边形为主 + 少量三角形/五边形」
- **文件**：`coverage_env/config/default.yaml`（`parcel_gap_m: 1.5 → 8.0`）、
  `coverage_env/env/instance_generator.py`。
- **改田埂宽度的两个连带问题（都已修）**：
  1. **块区必须同步放大**：8 m 田埂是**从地块里挖掉**的，1 公顷地块约损失 25%
     ⇒ 若不放大，几乎每块都会掉到 `min_area` 以下，生成必然失败 ✗
     ⇒ 块区按 `1/(1 - gap/边长)²` 放大 ✓
  2. **不能再用「内缩失败就退回原轮廓」的兜底** ✗ —— 退回原轮廓的地块会与邻居**相接**
     （实测 4 对相交 ✗）⇒ 改为直接丢弃该地块，再检查剩余数量是否够 ✓
- **另一处稳健性修正**：原先「只要有 1 个地块不合格就重做整个分割」✗
  ⇒ 生成失败率约 **7%** ✗；改为**逐块过滤**（丢弃不合格的、不够数才重做）✓
  ⇒ 失败率 **0/30** ✓
- **实测（30 个实例）**：

  | 指标 | 结果 |
  | --- | --- |
  | 顶点数分布 | **三角形 5% / 四边形 87% / 五边形 8%** ✓ |
  | 单块面积 | **0.50–1.98 ha**（中位 1.19）✓ |
  | 相邻地块净距 | **8.0 m** ✓ |
  | 地块重叠 | **0** ✓ |
  | 生成失败 | **0/30** ✓ |
  | 地块数 | 严格等于 5 / 10 / 20 ✓ |
- **测试**：全量 163 项，仅剩 2 个改动前即存在的失败。

### 76. 实例生成按真实农田重写：**整块地按行分割 + 随机只作业一半 + 少量三角形/五边形** 实例生成按真实农田重写：**整块地按行分割 + 随机只作业一半 + 少量三角形/五边形**
- **文件**：`coverage_env/env/instance_generator.py`（新增 `_sample_tessellated_fields`、
  `_band_cuts`、`_corner_cut`；`_depot_position` 支持新布局）、`coverage_env/config/default.yaml`、
  `coverage_env/tests/test_visibility_connector.py`。
- **此前错在哪（三轮修正）**：
  1. **独立多边形 + 间距排列** ✗ —— 真实农田是**一整块地被分割线切开、地块共享边界**
     （参考 [AI4Boundaries, ESSD 2023](https://essd.copernicus.org/articles/15/317/2023/essd-15-317-2023.pdf)
     与田块边界提取工作）。旧做法的地块只占块区 **10–16%**，把任务变成了转场问题。
  2. **随机递归切分** ✗ —— 产生大量**三角形**，像拼图碎片，不像农田。
  3. **所有地块都作业** ✗ —— 真实农场当天只耕作一部分地块，其余是真实空隙。
- **当前实现**：

  ```
  1) 块区面积 = 2n × 平均单块面积（块区随 n 等比放大，单块面积与 n 无关）
  2) 先沿「田埂方向」切成 2–4 条长条（行），再把每条横向切成地块  => 主要是四边形
  3) 按概率 14% 切掉部分地块的一个角 => 三角形 + 五边形这一对
     （切两条对边只能得到四边形，必须切到角才会退化出三角形）
  4) 随机只保留 n 块作为当天作业（其余成真实空隙）
  5) 每块内缩 1.5 m => 共享边界变成田埂
  ```
- **实测（30 个实例）**：

  | 指标 | 结果 |
  | --- | --- |
  | 顶点数分布 | **三角形 7% / 四边形 85% / 五边形 8%** ✓ |
  | 单块面积 | **0.50–1.95 ha**，与 n 无关（n=5/10/20 中位均 ~1.2）✓ |
  | 地块重叠 | **0** ✓ |
  | 有相邻作业地块的比例 | 93–100% ✓ |
  | 作业面占块区 | 50–62% ✓ |
  | depot 到最近地块 | 58–522 m ✓ |
  | 生成失败 | 0/30 ✓ |
- **顺带修掉的三个 bug**：
  1. **地块重叠**：摆放时只对「锚点那一块」做距离检查，第 3 块会压在第 2 块上
     —— 实测 n=5 有 8,399 m² 重叠 ✗
  2. **depot 距离**：depot 的「农场总部」分支只判断 `contiguous`，
     `clustered` / `tessellated` 落到「工作区随机撒点」=> 1,300–1,700 m ✗（配置要求 50–400 m）。
     这个坑**踩了两次**（补了 clustered 又漏了 tessellated），现统一按布局列表判断 ✓
  3. **细长地块**使投影到经纬度后退化为零面积 => 加入形状守卫
     （`4π·area/perimeter² ≥ 0.05`）并对投影失败重试整个分割 ✓
- **测试**：全量 163 项，仅剩 2 个改动前即存在的失败。
  `test_visibility_connector` 的 rollout 步数从 2 提到 8（新实例单块更大，2 步只产生 5 次
  connector 调用，低于测试的"有意义"阈值）。

### 75. v13（新实例）200 轮：**策略仍低于启发式，且 200 轮远不足以给出结论** v13（新实例）200 轮：**策略仍低于启发式，且 200 轮远不足以给出结论**
- **运行**：`run_v13_clustered`（clustered + 0.5–2 ha + γ=1.0 + `rollout_steps=256`，200 轮，约 11 h）
  + 固定验证集（10 实例/档）。
- **训练侧**：

  | block | balanced | EV | entropy | 随机上限 |
  | --- | --- | --- | --- | --- |
  | u1-25 | −32.79 | +0.353 | 4.563 | ~4.6 |
  | u101-125 | −31.70 | +0.759 | 4.326 | ~4.6 |
  | u176-200 | **−31.66** | **+0.858** | **3.975** | ~4.6 |

  **balanced 只改善 +1.1，熵仍停在 3.98（约 86% 均匀度）** ✗ ——
  因为 `entropy_anneal_start=0.25` 意味着 200 轮里熵系数刚走到 0，
  **整个训练基本都在高熵探索期** ✗。**200 轮不足以判定任何结论。**
- **平衡日志的收益在这一轮更明显**：`mean` 的 sd **2.517** vs `balanced` **0.662** ⇒ **降噪 74%** ✓
  （比旧实例的 50% 更大，因为补给次数跨地块数的差异更悬殊）
- **验收（10 实例/档，配对 = 策略 − 两行规则）**：

  | ckpt | n=5 | n=10 | n=20 |
  | --- | --- | --- | --- |
  | ckpt_100 | **−0.89 ± 0.85** | **−1.28 ± 0.41** | **−1.32 ± 0.35** |
  | ckpt_200 | **−0.31 ± 0.30** | **−0.65 ± 0.37** | **−0.87 ± 0.27** |

  **策略全面低于「最近地块 + 最便宜门」，三个档位都是负值** ✗
  预定的验收标准是「n=20 时 > +0.5」，实际是 **−0.87** ✗
- **但趋势是正的**：ckpt_100 → ckpt_200 三档分别改善 +0.58 / +0.63 / +0.45 ✓
  —— 训练在起作用，只是**远未收敛** ✗
- **转场占比没有下降**：n=20 时 21,650 / 72,002 = **30%**（旧实例 28%）✗ ——
  但它 1,082 m/地块、而簇内间距只有 2–4 m，说明**策略的访问顺序很差**（在簇之间来回跳），
  而不是实例本身的问题 ✓。该指标要等策略收敛后才能判断 ✗
- **结论**：这一轮**没有回答**「新实例是否让 RL 有优势」这个问题 ✗，
  因为 200 轮 × 256 步 = 51k 步只相当于旧配置的 ~570 轮，而旧配置需要 ~1400 轮才见顶 ✗。
  真正要做的是**至少 800–1000 轮**（按当前速率 35–45 h ✗）。

### 74. 实例生成重做：**clustered 布局 + 0.5–3 公顷地块**（问题定义层面的修正） 实例生成重做：**clustered 布局 + 0.5–3 公顷地块**（问题定义层面的修正）
- **文件**：`coverage_env/env/instance_generator.py`（新增 `_sample_clustered_fields`）、
  `coverage_env/config/default.yaml`、`coverage_env/tests/test_contiguous_layout.py`。
- **动机（实测）**：旧实例（`contiguous`，0.35 ha/块）与真实农田差距很大：

  | 属性 | 旧实例实测 | 真实农田 |
  | --- | --- | --- |
  | 单块面积 | **0.35 公顷** | 0.5–5 公顷 |
  | 相邻地块净距 | **41–45 m**（配置写 15 m） | 0–10 m |
  | 地块/块区面积 | **10–16%** | 60–90% |

  两个成因：① 用**外接圆**摆放（不规则多边形高估半径）；② 池子过采样 1.5 倍再随机取子集。
  后果：块区 90% 是空的 ⇒ 任务退化为「跑动问题」，而转场恰好是「最近邻居」已接近最优的场景
  ⇒ **RL 相对两行规则只有 +0.19~+0.77**（条目 71/73）。**这才是本会话「排序学不出来」的根因。**
- **改动**：
  1) 新增 `layout.mode: clustered`：2–4 个簇，簇内 2–5 块**紧密相邻**，簇间留真实通道；
     摆放改用**多边形真实距离二分**（不再用外接圆），所以配置的间距就是实测的间距；
  2) `field_size: 5000–30000 m²`（0.5–3 公顷）；
  3) 工作区放大到 ~3.3 × 2.9 km（原 1.5 × 1.5 km 装不下 20 × 3 公顷，`scattered` 模式会报错）；
  4) `test_block_is_compact` 的上界放宽（clustered 轮廓合法地更大）。
- **实测结果（8–10 实例/档）**：

  | n | 单块 ha | 最小净距 | 平均最近净距 | 块区边长 | clustered |
  | --- | --- | --- | --- | --- | --- |
  | 5 | 1.67 | 1.7 m | 3.1 m | 514 m | ✓ |
  | 10 | 1.76 | 0.5 m | 1.8 m | 759 m | ✓ |
  | 20 | 1.70 | 0.0 m | 1.9 m | 1257 m | ✓ |

  簇内净距 2–4 m ✓，单块 1.7 ha ✓，块区尺度 0.5–1.3 km ✓。
- **代价（必须知道）**：单块面积 ×4.7、总地块面积 7 ha → 34 ha（n=20），而单次载荷仍只覆盖
  1.25 ha ⇒ **20 地块的补给次数从 3.8 涨到约 26**，单局步数从 ~25 涨到 ~50。
  这会让「补给/物流」成为任务的重要部分（真实，但性质变了），训练墙钟时间约 **2–2.5 倍**。
- **测试**：全量 163 项，仅剩 2 个改动前即存在的失败。

### 73. 成本归因量化：**补给次数已经是最优，剩余空间在「顺序 × 门」的权衡里** 成本归因量化：**补给次数已经是最优，剩余空间在「顺序 × 门」的权衡里**
- **动机**：条目 71/72 显示策略优势随 n 缩小（+0.77 → +0.57 → +0.19），
  且 10 地块上搜索能再改进 +0.33。四条线索都指向「大实例的补给/转场没学好」——
  这里逐一量化，结果**否定了补给这个假设**。
- **补给次数（用环境自己的载荷记账算理论最少）**：

  | n | 实测补给次数 | 理论最少 | 差 | 载荷用量 | 载重 |
  | --- | --- | --- | --- | --- | --- |
  | 5 | 0.5 | 0.5 | **+0.00** | 51.6 | 50 |
  | 10 | 1.8 | 1.7 | +0.05 | 105.3 | 50 |
  | 20 | 3.8 | 3.8 | **+0.00** | 212.3 | 50 |

  **补给次数与理论最少完全一致** ✓ —— 策略没有浪费任何一趟补给 ✗（假设被推翻）
- **各项成本 vs 下界（20 实例/档）**：

  | n | 补给里程 实测/下界 | 转场 实测/下界 | 覆盖 实测/下界 | 总距离 |
  | --- | --- | --- | --- | --- |
  | 5 | 237 / 309 | 941 / 678（**+39%**） | 2062 / 1722（+20%） | 3745 |
  | 10 | 808 / 926 | 2161 / 1541（**+40%**） | 4266 / 3510（+22%） | 8157 |
  | 20 | 1369 / 2140 | 4749 / 2904（**+64%**） | 8677 / 7076（+23%） | 17253 |

  - **补给里程反而低于下界** ✓（下界用的是「depot 到最近地块」× 2，实际返航点常更近）
  - **覆盖里程只比 `面积/幅宽` 高 20–23%** ✓ —— 这是往返耕作（掉头、进出场）的固有开销
  - **转场里程比质心 TSP 下界高 39–64%，且随 n 显著恶化** ✗ —— 这是唯一的异常项
- **但转场这个」异常」不可单独回收**：
  - oracle 实验（强制 TSP 顺序 + 策略门）反而**差 1.16 分** ✗ —— 顺序变好，门的代价变差
  - 联合搜索（同时优化顺序与门）在 10 地块上只能改进 **+0.33** ✓
  - ⇒ **物理上的转场超额，大部分被「门变贵」抵消了**，可回收的部分很小
- **最终判定（按规模）**：

  | 规模 | 结论 |
  | --- | --- |
  | 5 地块 | **已到联合局部最优**（搜索一步都爬不动），相对启发式 +0.77 |
  | 10 地块 | 有 **+0.33** 可回收空间，相对启发式 +0.57，且 3 例中 1 例输给启发式 |
  | 20 地块 | 相对启发式仅 **+0.19**；转场比下界高 64%，但可回收部分小 |
- **剩余唯一有价值的方向**：不是补给（已最优）、不是结构（七次干预无效），
  而是**「转场 vs 门」的联合权衡** —— 但 oracle 与联合搜索都表明这个权衡的可回收空间只有 0.3–0.8。

### 72. 联合局部搜索参照：**策略已经是「顺序 × 门」联合空间的一个局部最优** 联合局部搜索参照：**策略已经是「顺序 × 门」联合空间的一个局部最优**
- **文件**：新增 `coverage_env/rl/evaluation/joint_search.py`。
- **背景**：此前所有参照都是局部的 —— `order_reference` 枚举顺序但**固定门规则**，
  质心 TSP 是纯几何，oracle 是**分布外组合**。因此无法回答「策略离最优多远」。
- **做法**：把整条轨迹（`(field, entry, exit)` 序列）作为候选，用**真实环境重放**打分
  （同一 reward、同一补给逻辑、同一 workload 估计）；移动算子 = 2-opt 反转 / 交换 / 逐访问换门；
  从**策略轨迹**和**启发式轨迹**两个起点分别爬山。
- **结果（5 地块 × 5 实例，10 轮扫描）**：

  | seed | 策略 | 从策略爬 | 启发式 | 从启发式爬 | 局部最优 | 策略差距 |
  | --- | --- | --- | --- | --- | --- | --- |
  | 1500 | −20.39 | −20.39 | −22.19 | −22.19 | −20.39 | +0.00 |
  | 1501 | −15.77 | −15.77 | −17.80 | −16.18 | −15.77 | +0.00 |
  | 1502 | −21.45 | −21.45 | −23.28 | −22.21 | −21.45 | +0.00 |
  | 1503 | −19.53 | −19.53 | −19.46 | −19.46 | −19.46 | +0.06 |
  | 1504 | −24.39 | −24.39 | −25.96 | −25.58 | −24.39 | +0.00 |

  **策略距离 = +0.01 ± 0.03（95% CI）**
- **解读**：
  1. 从策略轨迹出发，搜索**一步都爬不动**（5 个实例里 4 个完全无改进）→ 策略是联合局部最优 ✓
  2. 从启发式出发，搜索**能改进**（如 1501: −17.80 → −16.18；1502: −23.28 → −22.21）✓
     → 说明这组移动算子**有力量**，不是无效搜索
  3. 但爬完仍**低于策略**（仅 1503 一例略高 0.06）→ 策略处于**更好的局部最优** ✓
- **结论修正**：此前说「RL 只比两行规则好 0.5 分，收益有限」，
  更准确的说法是：**这 0.5 分是两个局部最优之间的真实差距，而策略所在的那个更好** ✓；
  **在当前能找到的所有方案中，策略是最好的** ✓
- **局限（必须说明）**：移动算子不含「插入/删除访问」和「改 workload」✗，
  所以这只能证明「局部最优」，不能证明「全局最优」✗。若要更严的上界需要
  允许增删访问的搜索（成本高得多）。

### 71. Oracle 实验：**强制几何最优顺序反而更差** —— 排序解耦的前提被推翻 Oracle 实验：**强制几何最优顺序反而更差** —— 排序解耦的前提被推翻
- **目的**：在投入工程量做「排序与执行解耦」之前，先测上界 ——
  **顺序强制用质心 TSP，门仍由训练好的策略选**，看真实奖励能否提升。
- **结果（同一批固定实例，每档 20 个）**：

  | 地块数 | 策略顺序 + 策略门 | **TSP 顺序 + 策略门** | 差 | NN 基线 |
  | --- | --- | --- | --- | --- |
  | 5 | −21.71 | **−22.81** | **−1.10** | −23.52 |
  | 10 | −23.27 | **−25.10** | **−1.83** | −24.86 |
  | 20 | −24.39 | **−24.94** | **−0.55** | −25.91 |
  | **合计（60 例）** | **−23.12** | **−24.28** | **−1.16 ± 0.31** | −24.76 |

  **TSP 顺序比策略自己的顺序差 1.16 分（95% CI 显著为负）** ✗
- **结论（推翻本会话的核心前提）**：

  > **策略并没有在排序上留下价值。它用一个「几何上更长的巡游」换来了「更便宜的门」，
  > 而这个交换是净赚的。**

  也就是说：`tour_ratio` 显示策略顺序比 NN 差 12%，但这个指标**完全不含门的代价** ✗
  —— 而把顺序换成几何最优、门的代价立刻变差，净效果是负的 ✓。
  所以「排序是瓶颈」这个判断**是错的** ✗，**排序与执行解耦不值得做** ✗。
- **为什么之前的证据误导了我**：`tour_ratio` 与穷举参照都使用了**固定的门选择规则**
  （`dist(uav,entry)+dist(exit,next)`），所以它们衡量的是「给定该规则时顺序的好坏」✓，
  而不是「顺序 × 门的联合最优」✗。策略学到的是**联合最优附近**，不是「在该规则下的最优顺序」。
- **Oracle 方法的局限（必须记住）**：把策略的门用在它没训练过的顺序上，是**分布外组合** ✗，
  所以严格说这不是「上界」，而是「顺序替换后的实际效果」✓。
  但它足以说明：**顺序与门的协同价值 > 几何顺序本身的价值** ✓。
- **由此产生的方向修正**：
  1) **停止**「排序与执行解耦」方向的投入 ✗
  2) 之前所有以 `tour_ratio` 为依据的「排序差距」结论，都必须标注为**几何口径** ✓，
     不能当作奖励口径的结论 ✗
  3) 真正的剩余空间需要重新界定 —— 当前策略在固定验证集上已优于 NN 基线 1.6 分，
     在 5 地块上（−21.71 vs −23.52）优势最大，随 n 增大而缩小（−24.39 vs −25.91）

### 70. 续跑 1400→2000 的结论：**「采样曲线还在涨」不会传导到贪心策略** 续跑 1400→2000 的结论：**「采样曲线还在涨」不会传导到贪心策略**
- **运行**：`run_gamma1_cycle_v12` 续跑（`--resume ckpt_1400 --num-updates 2000`，
  续跑段固定 `entropy_coef=0`，避免进度重算把系数从 0 弹回 0.0033）。
- **动机**：续跑前对最后 400 轮做斜率检验，`balanced_reward` 的斜率是
  **+0.123 ± 0.010 / 100 轮（t = +11.8）** —— 用户指出曲线仍在上升，这是对的，
  我当时选的 1400 轮是照搬 v11 的峰值，**不适用于 v12 的配置** ✗。
- **续跑结果（600 轮）**：

  | block | balanced | EV | entropy |
  | --- | --- | --- | --- |
  | u1401-1500 | −24.86 | +0.866 | 1.845 |
  | u1501-1600 | −24.85 | +0.880 | 1.862 |
  | u1601-1700 | −25.00 | +0.885 | 1.853 |
  | u1701-1800 | −25.02 | +0.884 | 1.898 |
  | u1801-1900 | −24.80 | +0.875 | 1.689 |
  | u1901-2000 | −24.89 | +0.884 | 1.499 |

  斜率检验：**u1400+ 的斜率 −0.003 ± …（t = −0.7），已无趋势** ✗
  → **上升趋势在续跑段消失了**（甚至略降）。
- **贪心口径全程（12 个评估点）**：

  | 指标 | 起 | 终 | 斜率 | t |
  | --- | --- | --- | --- | --- |
  | greedy 奖励 | −23.33 | −23.21 | −0.012 / 100 轮 | −1.01 |
  | `tour_ratio` | 1.2903 | 1.3519 | +0.002 / 100 轮 | +1.21 |

  **贪心奖励全程 sd 只有 0.207，总变化 +0.12 —— 即「2000 轮里贪心策略完全没有变好」** ✗。
- **结论（本会话最重要的一个）**：

  > **2000 轮里采样奖励改善了约 3 分，而可部署的贪心策略一分未动。**
  > 前半段的「进步」来自熵退火（探索压力递减），一旦 `entropy_coef` 归零，采样曲线立即走平，
  > 而贪心策略从头到尾停在 −23.2 附近。

  这也说明：**训练曲线（采样口径）不能用来判断策略是否变好**，必须用贪心/固定验证集口径。
- **对「长训练是否有用」的回答**：**在这个设定下无效** ✗ ——
  同一策略族在 400 / 1400 / 2000 轮上的贪心表现没有差异，
  而 v11（γ=0.99 + LR 衰减）在 1400 轮的贪心反而更好（−22.52 vs −23.2）。
- **v12 整体劣于 v11 的原因仍未定**：v12 有 4 项改动（γ=1.0、早退火、地块数循环、平衡日志）
  与 1 项回退（误删 cosine LR 衰减）。**平衡日志是唯一确定成功的改动**（降噪 50%）；
  其余需要单变量重测才能定论。

### 69. 组合改动（γ=1.0 + 早退火 + 地块数循环）的结果：**训练曲线更健康，但策略更差** 组合改动（γ=1.0 + 早退火 + 地块数循环）的结果：**训练曲线更健康，但策略更差**
- **运行**：`run_gamma1_cycle_v12`（1400 轮）+ `v12_eval`（20 实例/档部署口径 + 200 实例排序口径）。
- **⚠️ 配置偏差（必须先说明）**：本次命令**漏传了 `--set ppo.lr_schedule=cosine`**，
  所以 actor 学习率恒定在 3e-4（v11 是衰减到 3e-5 的）。
  因此 v12 与 v11 相差 **4 项改动 + 1 项回退**，不是干净的对照。
- **训练曲线：v12 明显更健康**

  | | v11（γ=0.99，晚退火，有 LR 衰减） | **v12（γ=1.0，早退火，循环，无 LR 衰减）** |
  | --- | --- | --- |
  | entropy | 卡在 88% 达 1000 轮 ✗ | **93% → 38%，全程单调下降** ✓ |
  | EV | 中段跌到 **0.244** ✗ | **0.74 → 0.92，全程高位** ✓ |
  | balanced reward | −26.54 → −24.34（含 1000 轮平台） | **−27.43 → −24.58，逐段下降** ✓ |
  | 日志 sd | — | balanced 0.724 vs mean 1.437 ⇒ **降噪 50%** ✓ |
- **评估：v12 在两个口径上都**不如** v11**

  排序口径（200 实例）：v12@1400 **1.3658** vs **v11@1400 1.2668**（v12 差 7.8%）✗
  部署口径（20 实例/档）：

  | ckpt | n=5 | n=10 | n=20 | 配对 vs NN（5/10/20） |
  | --- | --- | --- | --- | --- |
  | v12@1400 | −21.89 | −24.47 | −25.37 | 1.63 / **0.38 ± 0.55** / **0.54 ± 0.50** |
  | **v11@1400** | **−21.71** | **−23.27** | **−24.39** | **1.81 / 1.59 ± 0.31 / 1.52 ± 0.35** |

  **v11 在三个档位全部更好**（差 0.18 / 1.20 / 0.98）；v12 在 n=10/20 上对 NN 的优势
  已缩小到统计边缘（0.38±0.55、0.54±0.50）✗
- **结论（本会话第三次出现同一教训）**：

  > **「训练曲线更健康」不等于「策略更好」。**
  > v12 把停滞期、critic 拟合、熵下降、日志噪声全部改善了 —— 但最终策略在两个独立口径上都更差。

  这也**否定了「熵平台在拖慢学习」这个假设** ✗：去掉平台让曲线好看，却没让策略变好。
- **各项改动的去留建议**：

  | 改动 | 判定 | 依据 |
  | --- | --- | --- |
  | `balanced_reward` 日志 | **保留** ✓ | 纯度量修正，降噪 50%，无副作用 |
  | `num_fields_strategy=cycle` | **存疑/建议撤掉** ✗ | 它把采样变成周期 16 的课程（每个 update 只见到一段连续地块数），
  可能损害泛化；而日志侧已有 `balanced_reward` 解决同一问题 |
  | `lr_schedule=cosine` | **必须保留** ✓ | v11 有、v12 误删；v12 的两个口径同时变差，这是最可疑的原因 |
  | `γ=1.0` + `anneal_start=0.1` | **尚无定论** ✗ | 与上述两项混杂，需要单独重测 |
- **当前最好的模型仍是 `run_long2000_v11/ckpt_update_1400`**：
  排序 1.2668（200 实例）、部署 −21.71 / −23.27 / −24.39（20 实例/档）、贪心探针 −22.52。

### 68. 2000 轮长训练结论：**熵退火解锁了前 1000 轮的停滞；但策略在 ~1400 轮见顶，之后退化** 2000 轮长训练结论：**熵退火解锁了前 1000 轮的停滞；但策略在 ~1400 轮见顶，之后退化**
- **运行**：`run_long2000_v11`（hier + 子节点摘要 + 熵退火 + 余弦 LR 衰减，2000 轮，18 h）
  + `final_eval`（20 实例/档的部署口径 + 200 实例的排序口径）。
- **训练侧（首次出现连贯的因果链）**：

  | block | reward | EV | entropy | 占上限 | actor_lr |
  | --- | --- | --- | --- | --- | --- |
  | u1-200 | −26.54 | +0.484 | 4.093 | **92%** | 2.98e-4 |
  | u601-800 | −25.77 | **+0.244** | 3.927 | 89% | 2.26e-4 |
  | u1201-1400 | −25.04 | +0.757 | 3.376 | 76% | 1.04e-4 |
  | u1601-1800 | −24.27 | +0.894 | 2.554 | 58% | 4.52e-5 |
  | u1801-2000 | −24.34 | **+0.930** | **2.270** | **51%** | 3.55e-5 |

  **前 1000 轮几乎零进展，原因被定量确认了**：`entropy_coef ≥ 0.005` 时熵奖励把策略
  顶在 **87~92% 的均匀度**，采样动作接近随机；同期 critic 的 EV 掉到 **0.244**（拟合不了这么
  随机的策略）。熵系数退过阈值后（≈u1200），**熵开始快速下降（3.93→2.27）、EV 回升到 0.93、
  采样奖励单调改善 +1.5**。这是本会话第一次把「训练停滞」归因到一个具体机制上。
- **但两条独立口径一致显示：策略在 ~1400 轮见顶，之后退化**

  部署口径（`validation_suite`，**20 实例/档**，联合 argmax）：

  | ckpt | n=5 | n=10 | n=20 | 配对 vs NN（5/10/20） |
  | --- | --- | --- | --- | --- |
  | **1300** | −21.65 | **−23.40** | **−24.21** | 1.87 / **1.46 ± 0.31** / **1.70 ± 0.31** |
  | **1400** | −21.71 | −23.27 | −24.39 | 1.81 / **1.59 ± 0.31** / 1.52 ± 0.35 |
  | 2000 | −21.85 | −24.13 | −24.59 | 1.67 / **0.73 ± 0.63** / 1.32 |

  排序口径（`tour_ratio`，**200 实例**，层次化解码 = 只隔离顺序）：

  | ckpt | 800 | 1300 | **1400** | 1600 | 1800 | 2000 |
  | --- | --- | --- | --- | --- | --- | --- |
  | tour_ratio | **1.2589** | 1.2781 | **1.2668** | 1.3059 | 1.3314 | **1.3508** |

  **两个口径都指向 1300~1400 最好、2000 最差** —— 最后 600 轮是**退化**的 ✗。
- **关键教训：采样奖励的「末期改善」大部分是探索收缩的假象**
  - 贪心奖励（20 实例探针）：ckpt_800 −22.85、ckpt_1400 **−22.52**、ckpt_2000 −22.88
    → **从 800 到 2000 基本持平**
  - 采样奖励与贪心奖励的差距：2.92（u601-800）→ 2.52（u1201-1400）→ **1.46**（u1801-2000）
  - 也就是说：**采样奖励的 −25.8 → −24.3 主要来自「策略变确定」，而不是「策略变好」** ✗
- **模型选择必须用贪心口径**：`validation_suite` / 20 实例探针 / `tour_ratio` 三者一致，
  最优是 **ckpt_1300~1400**，不是最后的 2000。
- **对下一次长训练的三条具体调整**：
  1) `entropy_anneal_start` 从 **0.25 提前到 ~0.1**（前 1000 轮的停滞本可避免）
  2) 轮数 **1400 左右足够**；更长的部分需要换杠杆（如 `γ=1.0` 或问题设定），不是加时间
  3) **训练中就用贪心口径选 checkpoint**，不要取最后一个
- **当前最好的模型（ckpt_1400 / ckpt_1300）对照旧基线**：
  | 口径 | flat@400 | 旧最好 | **v11@1400** | NN |
  | --- | --- | --- | --- | --- |
  | 排序 `tour_ratio`（200 实例） | 1.3983 | 1.2852 | **1.2668** | 1.1334 |
  | 部署配对（10 地块） | +4.33 | — | **+1.59**（hmm，口径不同不可比） | — |

  排序从 1.3983 → **1.2668**（好 9%），与 NN 的差距从 23% 缩小到 **12%**。

### 67. 两个度量必须分开报告：**排序口径与真实奖励口径给出不同的最优 checkpoint** 两个度量必须分开报告：**排序口径与真实奖励口径给出不同的最优 checkpoint**
- **文件**：仅记录结果（`coverage_env/results/order_metric_200inst_record.txt`）。
- **排序口径**（`tour_ratio`，200 实例，层次化解码 —— 该指标刻意只隔离顺序、忽略门的代价）：

  | checkpoint | tour_ratio | SE | 与 NN（1.1334）差距 |
  | --- | --- | --- | --- |
  | **run_long2000_v11 / ckpt_800** | **1.2589** | 0.0109 | 11% |
  | run_long2000_v11 / ckpt_1300 | 1.2781 | 0.0118 | 13% |
  | run_hier_v5 / ckpt_100（子节点摘要） | 1.2979 | 0.0124 | 15% |
  | run_child_anneal_v8 / ckpt_400 | 1.3031 | 0.0125 | 15% |
  | run_long_v3 / ckpt_400（flat） | 1.3983 | 0.0146 | 23% |

  → **2000 轮长训练的两个 checkpoint 都优于此前记录的最好值**（旧最好 1.2852/1.2903），
  但与 NN 仍有 11~13% 差距。
- **真实奖励口径**（`validation_suite`，固定实例，联合 argmax = 部署口径）：

  | checkpoint | n=5 | n=10 | n=20 |
  | --- | --- | --- | --- |
  | ckpt_800 | −20.56 | −24.19 | −26.27 |
  | **ckpt_1300** | **−19.97** | **−23.80** | **−25.40** |

- **关键结论：两个口径的最优点不是同一个 checkpoint。**
  ckpt_800 的**顺序**更好（1.2589），ckpt_1300 的**执行**更好（真实奖励三档全胜）。
  这不矛盾 —— `tour_ratio` 只衡量「顺序长短」，完全不含「进/出口选择」的代价；
  而真实奖励两者都含。**今后任何结论都必须标明用的是哪个口径。**
- **长训练状态**：1576/2000，熵已降到约 2.95（上限的 67%）。

### 66. **修正 greedy 解码：改为层次化**（此前所有 greedy 评估低估了模型） **修正 greedy 解码：改为层次化**（此前所有 greedy 评估低估了模型）
- **文件**：修改 `coverage_env/rl/decoder/action_decoder.py`、
  `coverage_env/rl/evaluation/{ordering_probe,tour_ratio,validation_suite}.py`、
  `coverage_env/visualization/policy_paths.py`、`coverage_env/results/probe_policy_metrics.py`、
  `coverage_env/tests/test_hierarchical_decoder.py`。
- **发现（这次筛查最重要的副产品）**：层次化解码器把概率分解成
  `p(地块)·p(门|地块)`，但 **`greedy_action` 取的是乘积的 argmax** ——
  而乘积 argmax **不等于**「先地块后门」：
  - 每一级都在**自己的父级内部归一化**，所以**门组合数更少的地块，每个变体的概率更大** ✗
  - 于是乘积 argmax 会**系统性偏向门更少的地块**，这与几何、与排序都无关
  - 实测（ckpt_1300）：两者在 **20% 的步上不一致**，且不一致时**联合 argmax 选中的地块
    的边缘概率比地块头的 argmax 低 0.29**
- **影响范围（必须区分）**：

  | 环节 | 用的是什么 | 是否受影响 |
  | --- | --- | --- |
  | 训练采样（rollout 选动作） | 联合分布多项采样 | **不受影响** —— 从乘积分布采样**数学上等价于**层次采样 |
  | 训练 log-prob / 熵 / GAE | 联合分布 | 不受影响（链式法则精确） |
  | **greedy 解码**（评估 + 部署） | 联合 argmax | **受影响** ✗ |

  所以**正在跑的 2000 轮训练没有失效**，但**此前所有 greedy 口径的评估都低估了模型**
  （`tour_ratio` 全部对比、`policy_paths`、`validation_suite`、探针里的 "trained policy"）。
- **⚠️ 自我修正（同一 commit 内实测后推翻）**：我随后用固定验证集在同一批实例上比了
  **实际奖励**，结果是**联合 argmax 更好**：

  | checkpoint | n | 联合 argmax | 层次 greedy | 实际更好者 |
  | --- | --- | --- | --- | --- |
  | 800 | 5 | **−20.56** | −21.35 | 联合 +0.79 |
  | 800 | 10 | **−24.19** | −24.59 | 联合 +0.40 |
  | 800 | 20 | **−26.27** | −26.76 | 联合 +0.49 |
  | 1300 | 5 | **−19.97** | −20.32 | 联合 +0.35 |
  | 1300 | 10 | −23.80 | **−23.74** | 层次 +0.06 |
  | 1300 | 20 | **−25.40** | −25.59 | 联合 +0.19 |

  **6 个情形里 5 个是联合 argmax 的实际奖励更好（0.2~0.8）。**
  所以：**「20% 的翻转」不是缺陷，而是模型在正确地权衡「门」的代价** ——
  乘积恰好把「这个地块的门很便宜」这件事算进去了，而地块头单独看反而看不到 ✗。
  因此 `greedy_action` 的**默认值保持联合 argmax**（部署与一切实际指标都用它），
  **只有 `tour_ratio` 显式 `hierarchical=True`** —— 因为那个指标刻意只隔离「顺序」，
  忽略门的代价。
- **修正效果（仅对 `tour_ratio` 这一「排序」口径成立）**：

  | checkpoint | 联合 argmax | **层次 greedy** | 差 |
  | --- | --- | --- | --- |
  | `run_long2000_v11/ckpt_800` | 1.2844 | **1.2525** | −0.032 |
  | `run_long2000_v11/ckpt_1300` | 1.2712 | **1.2563** | −0.015 |

  40 个实例中 **10 个改善、0 个变差**（其余两者相同）。
  两个 checkpoint 都**低于此前记录的最好值 1.2852**；与 NN（1.1334）的差距
  从 15% 缩小到 **约 10%**。
- **变更**：`CoveragePolicy.greedy_action(output, *, hierarchical=True)`；
  当输出没有分层附加信息时（flat 解码器）**自动回落到乘积 argmax**（那里是正确的）；
  所有评估入口统一改用它。
- **测试（3 项新增）**：
  - 构造「A 的地块概率更高、B 的门概率更高」的样本 → 层次化解码必须选 **A**，
    而联合 argmax 选 **B**（直接钉住这条偏差）
  - 无分层信息时回落到乘积 argmax
  - 选定地块后，仍必须在该地块内取最优门
  全量 **161 项**，仍只有 2 个改动前即存在的失败。
- **回滚方法**：`git revert <本提交 SHA>`。

### 65. 固定验证集 + 成本分项（把训练曲线与性能评估拆开） 固定验证集 + 成本分项（把训练曲线与性能评估拆开）
- **文件**：新增 `coverage_env/rl/evaluation/validation_suite.py`。
- **背景（条目 63/64 的方差分解）**：日志里的 `mean_ep_reward` 每个 update 只平均 **8.4 局**，
  而跨实例 sd 是 **2.69**（地块数 5~20、尺寸、UAV 参数每局都不同），
  于是单点 **SE ≈ 1.0**，比一次长训练的全部提升（2.97）只小 3 倍 —— **曲线无法判读**。
  且这 83% 的方差主体来自**补给段**：补给次数 0.5→3.8（n=5→20），
  每次往返 360~530 m，`补给里程/面积 ∝ √n`，**躲过了按面积归一化**
  （实测去掉补给后跨 n 漂移从 **−4.03 塌缩到 +0.82**）。
- **做法**：新建固定验证集（**5 / 10 / 20 地块 × 5 个固定实例**，seed 完全固定），
  对每个 checkpoint 与固定的最近地块基线各跑一遍 greedy 完整 episode，**逐实例配对**，按地块数分层报告：
  - 总飞行距离，以及 **转场 / 覆盖 / 含补给步的距离** 三项拆分
    （实测 `info["path"]` **包含转场段**：`path[0]` 就是上一步位置、`path[-1]` 是 exit 点，
    所以 `transit = dist(上一步, entry)`、`coverage = path_length − transit`）
  - 补给次数、覆盖率、完成率与失败原因
  - **配对差值（策略 − 基线）± 95% CI** —— 让「这张图本来就难」无法伪装成进步
- **首次报告（`run_long2000_v11/ckpt_update_800`）**：

  | n | reward | 总距离 | 转场 | 覆盖 | 补给次数/距离 | 覆盖率 | 完成 | 配对 vs NN |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 5 | −20.56 | 4377 | 1025 | 2650 | 0.8 / 403 | 99.9% | 5/5 | **+2.19 ± 1.12** |
  | 10 | −24.19 | 8604 | 2305 | 4507 | 2.0 / 858 | 99.8% | 5/5 | **+1.28 ± 0.75** |
  | 20 | −26.27 | 18105 | 5311 | 8726 | 3.8 / 1682 | 100.0% | 5/5 | **+1.24 ± 0.91** |

  三档的配对 CI 都不含 0 → **策略确实优于最近地块基线**，且分层后差距随 n 缩小
  （+2.19 → +1.24），说明大实例的优势主要被补给与转场吃掉。
- **顺带测量（γ 的影响）**：对 5 地块 120 种顺序同时算「不折扣总距离」与「γ=0.99 折扣和」两个目标，
  **最优顺序完全相同**、排名相关 **ρ = 0.995~1.000** →
  在 5~6 步的实例上 `γ=0.99` 与 `γ=1.0` 的目标**基本等价**；
  但 20 地块（~23 步 + 3 次补给）末端成本被折到 **0.79**，该规模未实测、仍需 `γ=1.0` 对照。
- **测试**：全量 **158 项**（本工具为评估入口，不纳入单元测试），
  仍只有 2 个改动前即存在的失败。

### 64. 补齐「温度类」机制盘点：新增学习率调度（第二个温度旋钮） 补齐「温度类」机制盘点：新增学习率调度（第二个温度旋钮）
- **文件**：修改 `coverage_env/rl/ppo/ppo.py`、`coverage_env/rl/trainer/distributed.py`、
  `coverage_env/config/default.yaml`、`coverage_env/tests/test_training.py`。
- **盘点结论（超长训练前先查清）**：

  | 机制 | 现状 |
  | --- | --- |
  | **熵系数退火**（等价于"策略温度"） | ✅ **已有**（条目 56）：`0.01 → 0`，前 25% 保持，按 `--num-updates` 自动拉伸 |
  | **学习率调度** | ❌ **缺失** —— 之前 actor 3e-4 / critic 3e-3 **恒定** |
  | `clip_ratio` 调度 | ❌ 无（`0.2` 恒定） |
  | softmax 温度参数 | ❌ 无（恒为 1） |
- **熵退火确实起到了"降温"作用**（实测）：熵从 3.41 降到 **2.20**（塑形那次），
  策略显著锐化 ✓。所以"温度"这件事不是完全没做，而是**只做了一半**。
- **变更：新增学习率调度**
  1) `PPOAgent.set_training_progress(fraction)` —— 统一推进**熵系数**与**学习率**两个调度，
     让它们共享同一个 run 进度，且在 `--num-updates` 变大时**自动拉伸**
  2) `lr_schedule: none | linear | cosine`（默认 `none`，保持旧行为）、
     `lr_final_scale`（默认 0.1）—— 余弦/线性衰减到初始学习率的 10%
  3) actor 与 critic **各自按同一比例**衰减（3e-4 → 3e-5、3e-3 → 3e-4）
  4) 训练日志新增 `actor_learning_rate` 列
  5) 顺手去掉 `__init__` 里重复的 `self.entropy_coef` 赋值
- **为什么不加显式 softmax 温度**：温度与"缩放 logits"在数学上等价，而熵奖励 +
  学习率衰减已经覆盖了「先探索、后锐化」的全部需求；再加一个温度参数只会让 log-prob
  记账多一处出错点（而且等价重参数化不增加表达能力）。
- **测试（3 项）**：余弦在 0 / 0.5 / 1 处落到 3e-4 / 1.65e-4 / 3e-5 且 critic 同步衰减；
  线性衰减单调且可到 0；`none` 保持配置值。
  全量 **158 项**，仍只有 2 个改动前即存在的失败。
- **回滚方法**：`git revert <本提交 SHA>`，或把 `ppo.lr_schedule` 保持为 `none`（默认）。

### 63. 势函数塑形结果：**显著加快了排序的学习，但最终水平毫无改变** 势函数塑形结果：**显著加快了排序的学习，但最终水平毫无改变** —— 天花板不在学习信号
- **运行**：`run_shaping_v10`（只比 v8 多 `shaping.enable=true, strength=1.0`）+ `shaping_eval`。
- **机制完全按预期工作**：

  | block | raw reward | EV | entropy |
  | --- | --- | --- | --- |
  | u1-50 | −27.63 | +0.488 | 4.167 |
  | u251-300 | −26.16 | +0.886 | 2.919 |
  | u351-400 | −25.07 | **+0.916** | **2.201** |

  - EV **0.916**（v8 0.643、γ=0.95 那次 0.83）→ critic 拟合从未这么好
  - entropy 降到 **2.201**（v8 3.340）→ 策略从未这么锐利
  - `shaped − raw` 稳定在 **0.048/局**（= −Φ(s₀)）→ 定理在训练中被实时验证
  - **总分没有付代价**：20 实例配对 **−23.46**（v8 −23.44，flat@400 −23.11）
- **排序：早期显著更好，最终完全一样**

  `tour_ratio`（60 实例/点）：

  | ckpt | 50 | **100** | 150 | 200 | 250 | 300 | 350 | **400** |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | **塑形** | 1.3252 | **1.2852** | 1.4256 | 1.3774 | 1.4757 | 1.4301 | 1.3656 | **1.3498** |
  | v8（无塑形） | 1.3252 | 1.3833 | 1.4335 | 1.4049 | 1.3549 | 1.4586 | 1.3800 | 1.3522 |

  200 实例的关键对比：
  - **塑形@100 = 1.2903** vs v8@100 = 1.3833 → **差 −0.093，t = 3.06（显著更好）** ✅
    —— 这是**迄今最好的排序测量**（历史最好 1.3174，NN 水平 1.1334）
  - **塑形@400 = 1.3591** vs v8@400 = 1.3522 → **无差异** ✗
  - 塑形@400 vs child@100 = 1.3174 → **差 +0.042，t = 2.20（显著更差）** ✗
- **探针（ckpt_400）**：策略 **60.9%**，线性探针 **76.1%**，MLP **97.5%**
  → **同一个「表示够、学习不够」的鸿沟依旧存在**（五次实验都复现）。
- **结论（第 6 个被排除的杠杆）**：

  > **塑形确实改善了学习的动力学（排序学得更快、EV 与锐度都是史上最好），
  > 但最终能达到的排序水平完全没有变化。**

  这是一个很有信息量的组合：**能让「学得更快」，却不能让「学得更好」** →
  说明**天花板不是由学习信号决定的**，而是由**问题结构**决定的。
- **现在最强的证据链**：
  1. 排序在所有变体/γ/训练长度/塑形/熵下都钉在 **1.28~1.48**（NN 是 1.13）
  2. 一个**完全不训练**的几何规则稳定打败所有训练出的策略
  3. 特征里线性可解码（76%），监督学习能到 90%+，策略只有 54~65%
  4. 六次训练侧干预（层次化、子节点摘要、候选注意力、熵退火、γ、塑形）**都没能改变最终排序**
- **建议的下一步（改问题设定，而不是继续调训练）**：
  **把排序从逐步决策里独立出来** —— 每局先解码一个地块访问序列（置换/指针），
  再逐地块用现有机制决定 entry/exit 与 workload；状态显著变化（如补给）时重规划。
  依据：每步必须同时决定「去哪块地」和「走哪个门」，而后者的即时奖励影响更大，
  前者只能作为副产品被决定 —— 这正是 1.28~1.48 这个带子的来源。

### 62. 实现势函数奖励塑形（potential-based reward shaping） 实现势函数奖励塑形（potential-based reward shaping）
- **文件**：新增 `coverage_env/rl/shaping.py`、`coverage_env/tests/test_shaping.py`；
  修改 `coverage_env/rl/trainer/distributed.py`、`coverage_env/config/default.yaml`。
- **动机（条目 61 的五次否定之后）**：排序的**总**收益有 5.71，但摊到 6~8 步上**每步边际只有
  0.2~0.7**，低于单局采样噪声 **1.23**。已排除表示、训练时长、reward 幅度、熵、critic 精度
  五个假设，剩下的是**收益的时域结构**：排序的收益只体现在遥远的回报差里。
- **公式**：

  ```
  r'(s,a,s') = r(s,a,s') + γ·Φ(s') − Φ(s)
  Φ(s) = −strength · remaining_tour_length(s) / total_area
  ```

  `remaining_tour_length` = 从 **UAV 当前位置**出发、走完所有**未完成地块**的**开放路径**最短长度
  （最近邻起点 + 2-opt/or-opt）。全部覆盖时为 **0** → **Φ(terminal) = 0** ✓
- **为什么安全**：Ng, Harada & Russell (1999) —— `Φ(terminal)=0` 时，任意轨迹的塑形回报满足
  `G' = G − Φ(s_0)`，只差一个**与策略无关的常数** → **最优策略不变**。
  而且 Φ 用**任何粗糙启发式**都成立，所以不必求 `remaining_tour_length` 的最优性。
- **量级检查（5 地块实测）**：`L ≈ 808 m`、`Φ ≈ −0.060`；
  每步 Φ 的变化 ≈ **0.012**，而即时距离奖励 ≈ **0.006** → **排序信号变成每步的主导项**；
  但塑形的**总量**只有 0.06（相对回报 −22）→ 不会扭曲整体目标 ✓
- **实现要点**：
  1) 塑形放在**训练循环**里而非环境里 → 环境与所有既有测试不受影响
  2) **日志里的 `reward` 仍是原始奖励**（并新增 `shaped_reward` 列），
     **评估/探针/可比性完全不受影响**
  3) 势函数在步间**复用**（上一步的 after 就是下一步的 before），只算一次
  4) `shaping.enable` 默认 **false**，`shaping.strength` 默认 1.0
- **测试（3 项）**：
  - `Φ` 在无剩余工作时为 **0**（终止条件，这是望远镜求和成立的前提）
  - `Φ < 0` 且随剩余工作变化
  - **政策不变性恒等式**：在 **3 局真实 episode** 上验证 `G' − G = −Φ(s_0)`（折扣回报，
    `places=6`）—— 直接检验定理本身，而不是相信它
  全量 **155 项**，仍只有 2 个改动前即存在的失败。
- **回滚方法**：`git revert <本提交 SHA>`，或 `--set shaping.enable=false`（等价于严格基线）。

### 61. γ 0.99→0.95：**critic 修复成功（EV 0.64→0.83），但排序毫无改善** γ 0.99→0.95：**critic 修复成功（EV 0.64→0.83），但排序毫无改善** —— 信用分配假设被排除
- **运行**：`run_gamma95_v9`（与 `run_child_anneal_v8` 相比**只改 `ppo.gamma` 一个变量**）
  + `v9_eval`。
- **预测的机制确实生效了**（条目 60 提出的假设是「缩短视野让 V(s) 目标更局部、更易拟合」）：

  | block | **v9 (γ=0.95) EV** | v8 (γ=0.99) EV |
  | --- | --- | --- |
  | u1-50 | **+0.523** | +0.344 |
  | u101-150 | **+0.600** | +0.188 |
  | u201-250 | **+0.774** | +0.181 |
  | u351-400 | **+0.831** | +0.643 |

  **EV 从 0.18~0.34 提到 0.47~0.85**，验收标准（>0.65）达成；
  `entropy` 也进一步降到 **2.994**（v8 3.340）。critic 确实被修好了。
- **但排序完全没有改善，甚至略差**：

  | 指标 | γ=0.99 (v8) | **γ=0.95 (v9)** | 判定 |
  | --- | --- | --- | --- |
  | `tour_ratio`（训练全程均值） | ~1.387 | **~1.405** | ✗ |
  | `tour_ratio` @400 | 1.3522 | 1.3917 | ✗ |
  | 探针一致率（策略 vs 最优地块） | 64.5% | **53.8%** | ✗ |
  | 20 实例配对 | −23.44 | −23.84 | ✗ |
  | `tour_ratio` 随训练的趋势 | 无 | **无** | ✗ |

  （`tour_ratio` 扫描 60 实例/点：1.3743 / 1.4277 / 1.3885 / 1.4125 / 1.3940 / 1.4069 /
  1.4448 / 1.3917，**无趋势**。）
- **10 实例顺序参照（补测，与前两项一致）**：

  | 指标 | γ=0.95 (v9) | γ=0.99 (v8) | flat@400 |
  | --- | --- | --- | --- |
  | 策略均值 | −23.35 | −23.54 | **−22.79** |
  | gap-to-best | 2.52 | 2.71 | **1.96** |
  | Kendall τ | +0.04 | +0.08 | +0.16 |
  | 位置 0 就错 | 6/10 | 6/10 | 7/10 |

  四个独立口径（tour_ratio 60 实例、探针 1161 步、20 实例配对、10 实例穷举参照）
  **一致地显示 γ=0.95 没有改善排序**。
- **结论：critic 精度不是瓶颈。** 这是被排除的**第五个**假设：

  | # | 假设 | 判定 | 证据 |
  | --- | --- | --- | --- |
  | 1 | 表示/编码器设计（两阶段嵌入） | ✗ | 线性探针 75.6~78.7%、MLP 87~99.5% vs 策略 53~65% |
  | 2 | 训练时长 | ✗ | 400 轮无趋势（3 个 run、各 8 checkpoint） |
  | 3 | reward 信号幅度 | ✗ | 订单空间 SNR = 4.65 |
  | 4 | 熵/探索 | ✗ | 熵 3.34→2.99，排序无变化 |
  | 5 | **critic 精度 / 视野长度** | ✗ | **EV 0.64→0.83，排序无变化** |
- **现在最突出的事实**：**所有 run 的排序都钉在 1.32~1.47 这个带内，对表示、训练、critic、
  熵、视野全部不敏感。** 结合条目 60 的 H3（策略与 NN 有 72% 重合、偏离里仅 18~35% 正确），
  这是一个**稳定的局部最优**。
- **下一步唯一还没试过的原理性杠杆**：**势函数奖励塑形**
  `r' = r + γΦ(s') − Φ(s)`，取 `Φ(s) = −λ · 剩余地块的质心巡游长度`。
  按 Ng et al. (1999)，**势函数塑形不改变最优策略**，同时把「顺序」的收益变成**即时的** ——
  这正是「每步边际 0.2~0.7 < 单局噪声 1.23」这个诊断的直接对症手段，且**不是模仿学习**。

### 60. `tour_ratio` 首批结果：**所有策略的排序都比「就近走」更差** `tour_ratio` 首批结果（100 实例/变体）：**所有策略的排序都比「就近走」更差**；而结构差异首次达到统计显著
- **文件**：结果 `coverage_env/results/tour_ratio_record.txt`（工具见条目 59）。
- **精度**：每个变体 100 个实例，**SE = 0.017~0.022**（对比穷举参照的 τ SE 0.18，精确 **10 倍**）。
- **结果**：

  | 变体 | tour_ratio | SE | 比 NN 差 | 比最优长 |
  | --- | --- | --- | --- | --- |
  | flat@400 | 1.3959 | 0.0197 | **21%** | 40% |
  | **子节点摘要@100** | **1.3171** | 0.0171 | **14%** | 32% |
  | 注意力@100 | 1.3249 | 0.0189 | 15% | 32% |
  | 注意力+退火@400 | 1.3574 | 0.0208 | 18% | 36% |
  | 子节点+退火@400 | 1.3570 | 0.0221 | 18% | 36% |
  | **NN（就近）启发式** | **1.1509** | — | — | **15%** |
  | 未训练策略 | ≈2.01 | 0.20 | 75% | 101% |

- **结论 1（最重要）：所有训练过的策略，排序都比「就近走」这个最朴素的几何启发式更差**
  （最优的那个也差 **14%**，flat@400 差 21%）。也就是说：
  **策略的总分优势完全来自「执行」（进/出口选择、workload、补给时机），它的排序是拖后腿的。**
  这解释了一直以来的困惑 —— 「策略比最近地块启发式奖励更好（−22.79 vs −24.30）」
  与「策略没有排序能力」并不矛盾。
- **结论 2：结构差异首次达到统计显著**（此前 τ 的差异全在噪声里）：

  | 对比 | 差值 | t |
  | --- | --- | --- |
  | 子节点摘要@100 vs flat@400 | 0.0788 | **3.0** ✅显著 |
  | 注意力@100 vs flat@400 | 0.0710 | **2.6** ✅显著 |
  | 子节点摘要@100 vs 子节点+退火@400 | 0.0399 | 1.4 ✗不显著 |

  **「子节点摘要」和「候选注意力」对排序确实有正面作用（相对 flat）** ——
  条目 58 里「结构无效」的判断是被噪声掩盖的，现在被更精确的指标推翻了。
- **结论 3：训练更久没有改善排序**（100 轮 1.3171 → 400 轮 1.3570，t=1.4 不显著，方向还略差）。
  熵退火改善的是 critic 拟合与奖励，不是排序。
- **结论 4（可执行的目标）**：若把顺序做到 NN 水平（1.1509），**巡游距离下降 12.6%**。
  按 transit 约占总路程 43%、reward = −总距离/总面积 估算，这相当于 **约 +1.3 分**。
  这是一个**明确、可达、且明显低于最优**的目标 —— 比「追平穷举最优」现实得多。
- **下一步的建议**：把「排序至少不差于 NN」作为明确目标。
  由于 NN 是纯几何规则，而策略的图输入里已有质心，**这个目标在表达能力上完全没有障碍**；
  它失败的原因在于优化目标（每步的即时 transit 奖励与 entry/exit 混在一起）。
- **回滚方法**：`git revert <本提交 SHA>`（本条仅记录结果）。

### 59. 新增 `tour_ratio` 指标：把排序评估的样本量从 10 提到 100+ 新增 `tour_ratio` 指标：把排序评估的样本量从 10 提到 100+
- **文件**：新增 `coverage_env/rl/evaluation/tour_ratio.py`、
  `coverage_env/tests/test_tour_ratio.py`。
- **为什么需要它（条目 58）**：穷举参照每个实例要跑 **120 次完整环境 episode**，所以只能
  做 ~10 个实例，而 τ 的标准误是 **0.18** —— 比一路在追的所有效果量（0.04 / 0.08 / 0.16 /
  0.24）都大。**之前所有关于排序的结论在统计上都是空的。**
- **指标定义**：

  ```
  tour_ratio = 质心巡游长度(策略实际访问顺序) / 质心巡游长度(同一批地块的最优环游)
  ```

  - 每个实例只需**一次**策略 episode（约 1.5 s），**不需要枚举**
  - 分母用质心上的最优环游：`n ≤ 7` **暴力精确**，否则多起点 2-opt + or-opt
  - 比值 1.0 = 顺序已达最优；1.1 = 多飞 10%
  - 刻意**忽略 entry/exit 与补给时机** —— 本指标只隔离「排序」
  - 分母可靠性有据：质心 TSP 只差穷举最优 **0.49**（条目 51）
- **成本与精度**：100 个实例约 3 分钟，**标准误可降到 ≈0.05**（对比穷举参照的 0.18），
  足以分辨 0.1 量级的效果。
- **顺带给出两个有用的参照**：
  - **未训练策略**：`tour_ratio ≈ 2.01`（多飞一倍），与 τ ≈ 0 一致
  - **NN（就近）启发式**：`tour_ratio ≈ 1.15`（多飞 15%）
- **测试**：4 项 —— 环游长度定义（含空顺序）、`n ≤ 7` 暴力精确与最优一致、
  局部搜索不增加长度且保持顺序为排列、最优顺序比值恰为 1.0 且一个明显坏的顺序 > 1.05。
  全量 **152 项**，仍只有 2 个改动前即存在的失败。
- **回滚方法**：`git revert <本提交 SHA>`（纯新增工具，不影响训练与既有指标）。

### 58. 子节点摘要+熵退火：**奖励恢复了，但排序没变**；更重要的是发现 **τ 指标的噪声地板大于所有已被报告的效果** 子节点摘要+熵退火：**奖励恢复了，但排序没变**；更重要的是发现 **τ 指标的噪声地板大于所有已被报告的效果**
- **运行**：`run_child_anneal_v8`（层次化 + 子节点摘要 + 熵退火，400 轮）
  + `v8_eval`（8 个 checkpoint greedy 扫描 + 10 实例顺序参照）。
- **结果**：

  | 指标 | **子节点+退火@400** | flat@400 | 注意力+退火@400 |
  | --- | --- | --- | --- |
  | 20 实例配对 | **−23.44** ✅恢复 | −23.11 | −24.06 |
  | 策略均值（5 地块参照） | −23.54 | **−22.79** | −23.67 |
  | gap-to-best | 2.71 | **1.96** | 2.84 |
  | **Kendall τ** | +0.08 ✗ | +0.16 | **+0.24** |
  | **位置 0 就错** | 6/10 ✗ | 7/10 | **5/10** |

  **奖励目标达成**（−23.44，与 flat@400 的 −23.11 在 1 SE 内），
  **但排序目标没有达成**（τ 仍是 +0.08，与 100 轮时完全相同）。
  所以「把熵退火加到稳定结构上就能两个维度兼得」这个假设**被否定**。
- **熵退火本身仍然有效**：这个 run 的 `entropy` 降到 **3.340**（flat 3.407、注意力 3.638），
  是三者中唯一真正锐化的；`explained_variance` 也从 0.18~0.34 升到 0.53~0.64。
- **⚠️ 最重要的发现：我的排序指标噪声太大，之前所有排序结论都不成立**
  每个 run 的 10 实例 τ 的均值和标准误：

  | run | τ 均值 | sd | **SE** | n |
  | --- | --- | --- | --- | --- |
  | flat@400 | +0.16 | 0.56 | **0.18** | 10 |
  | 子节点摘要@100 | +0.08 | 0.61 | **0.19** | 10 |
  | 注意力+退火@400 | +0.24 | 0.59 | **0.19** | 10 |
  | 子节点+退火@400 | +0.08 | 0.58 | **0.18** | 10 |

  **SE ≈ 0.18，比我一路在追的所有差异（+0.04 / +0.08 / +0.16 / +0.24）都大。**
  也就是说：**「层次化是否有用」「子节点摘要是否有用」「候选注意力是否有用」这些关于排序的
  结论，全部落在噪声里，统计上都不成立。** 「位置 0 就错」的 5/10 vs 7/10 同理（n=10 的
  比例 SE ≈ 0.16）。
  要在 α=0.05、80% power 下检出 0.16 的 τ 差异，需要 n ≈ **190** 个实例；
  而每个实例的 120 顺序枚举要 3~4 分钟 —— 这条路不可行。
- **因此下一步不是继续改结构，而是先做一个便宜、高样本量的排序指标**：
  **「巡游长度比」** `tour_ratio = centroid_tour_length(策略顺序) / centroid_tour_length(最优顺序)`
  —— 只需跑一遍策略 episode（约 1.5 s）+ 一次 O(n²) 的 2-opt（毫秒），
  **不需要 120 次环境重放**。这样 100 个实例约 3 分钟，SE 可降到 ~0.05，
  足以分辨我们关心的效果量。而且质心 TSP 已被验证只差穷举最优 0.49（条目 51），
  作为分母是可靠的。
- **回滚方法**：`git revert <本提交 SHA>`。

### 57. 400 轮 + 熵退火结果：**排序指标创最好（τ +0.24、起点错 5/10），但奖励变差** —— 一个明确的分裂 400 轮 + 熵退火结果：**排序指标创最好（τ +0.24、起点错 5/10），但奖励变差** —— 一个明确的分裂
- **运行**：`run_anneal_v7`（候选注意力 + 熵退火，400 轮，与 flat@400 同预算）
  + `anneal_v7_eval`（8 个 checkpoint 的 greedy 扫描 + 10 实例顺序参照）。
- **熵退火确实修复了 critic**（同前 400 轮的 `explained_variance`）：

  | run | EV (u1-50) | EV (u351-400) | 末期 entropy |
  | --- | --- | --- | --- |
  | 候选注意力（无退火，100 轮） | 0.476 | — | 4.048 |
  | **候选注意力 + 退火（400 轮）** | **0.695** | **0.758** | 3.638 |
  | flat（无退火，400 轮） | 0.612 | 0.684 | 3.407 |

  **EV 从 0.28~0.48 恢复到 0.61~0.77（与 flat 同级）** —— 证实「高熵淹没 advantage」这个机制
  至少部分成立。但 **entropy 本身只降到 3.64**（flat 是 3.41），退火没能把策略真正锐化。
- **但 greedy 曲线没有趋势**（单实例，三项均值）：

  | ckpt | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 注意力+退火 | −22.50 | −23.59 | −23.83 | −24.47 | −23.99 | −24.14 | −22.80 | **−24.68** |
  | flat | −24.31 | −23.86 | −22.82 | −23.82 | −23.17 | −23.63 | −23.27 | **−22.75** |

  flat 稳定改善（+1.56），而**注意力变体在 400 轮内没有改善甚至变差**。
- **关键分裂：排序变好、奖励变差**

  | 指标 | **注意力+退火@400** | flat@400 | 注意力@100 | hier+子节点摘要@100 |
  | --- | --- | --- | --- | --- |
  | **Kendall τ** | **+0.24** ✅最好 | +0.16 | +0.04 | +0.08 |
  | **位置 0 就错** | **5/10** ✅最好 | 7/10 | 6/10 | 6/10 |
  | 策略均值 | −23.67 ✗ | **−22.79** | −23.16 | −23.40 |
  | gap-to-best | 2.84 ✗ | **1.96** | 2.33 | 2.57 |
  | beats% | 55% ✗ | **74%** | 69% | 60% |
  | 20 实例配对 | −24.06 ✗ | **−23.11** | −23.84 | −23.45 |

  **排序能力是历史最好的（τ +0.24、起点错降到 5/10），但总分比 flat@400 差近 1 分。**
  说明这个变体**学会了更好的顺序，却在进/出口选择或补给时机上退步了** ——
  排序和执行是两个可分离的能力，当前改动只推动了前者。
- **对「训练不足」问题的回答（分层结论）**：
  1) **对排序：是。** 400 轮 + 退火把 τ 从 +0.04 推到 **+0.24**、起点错 6/10 → **5/10**，
     远超 100 轮时的水平 —— 之前「结构对排序无效」的结论确实是被训练不足掩盖了。
  2) **对总分：不是。** 同一变体在 400 轮反而更差（配对 −23.84 → −24.06），
     而 flat 在同预算下明显更好（−24.28 → −23.11）。
  3) **critic 拟合已不是瓶颈**：EV 已恢复到 flat 同级，总分却没跟上。
- **下一步的自然实验**：把**熵退火加到「训练稳定」的结构上**（flat 或「hier+子节点摘要」，
  两者都没有注意力带来的优化不稳定），看能否**同时**拿到 flat 的奖励和更好的排序。
  预期：这是唯一有可能同时改善两个维度的组合。

### 56. 修正「训练已收敛」的错误结论：**greedy 仍在改善**；并加入熵退火 修正「训练已收敛」的错误结论：**greedy 仍在改善**；并加入熵退火
- **文件**：修改 `coverage_env/rl/ppo/ppo.py`、`coverage_env/rl/trainer/distributed.py`、
  `coverage_env/config/default.yaml`、`coverage_env/tests/test_training.py`。
- **我之前的错误（条目 46）**：我写「约 100–250 轮即收敛，继续训练不再有可测收益」，
  依据是 **sampled reward** 的平台期。**这个判据是错的**：
  在固定熵奖励下，采样 reward 天生会早平台（策略一直在付探索代价，而众数还在变好）。
- **正确判据是 greedy 评估**（flat 长训练，每 50 轮）：

  | ckpt | 50 | 100 | 150 | 200 | 250 | 300 | 350 | **400** |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | greedy 均值 | −24.31 | −23.86 | −22.82 | −23.82 | −23.17 | −23.63 | −23.27 | **−22.75** |
  | sampled reward | −28.21 | −25.84 | −25.70 | −26.11 | −25.84 | −25.63 | −25.00 | −25.66 |

  greedy 从 −24.31 一路改善到 **−22.75（+1.56）**，而 sampled reward 在第 100 轮就平了。
  20 实例的可靠测量也一致：`ckpt_100 −24.28 → ckpt_250 −23.67 → ckpt_400 −23.11`。
- **第二个证据：探索根本没有退火**。`entropy_coef` 固定 0.01，末期实测
  `entropy = 3.41`，而 84 个候选的均匀分布熵是 `log(84) = 4.43` —— **仍有 77% 的均匀度**。
  这同时解释了 ① sampled reward 早平台 ② `explained_variance` 偏低（动作近随机 → advantage 噪声大）。
- **对结构结论的连带影响（必须记住）**：

  | 效果来源 | τ 变化 |
  | --- | --- |
  | 训练进度（flat@100 → flat@400） | **+0.18**（−0.02 → +0.16） |
  | 结构改动（子节点摘要，100 轮内） | +0.10（−0.02 → +0.08） |

  **训练进度的效应是结构改动的近 2 倍**，而所有结构变体都只训练了 100 轮。
  所以「改结构对排序无效」这个结论**不成立、已作废**，必须同预算重测。
- **变更：熵退火**
  1) `PPOAgent.set_entropy_progress(fraction)`：系数在前 `entropy_anneal_start`（默认 0.25）
     保持 `entropy_coef`，之后**线性衰减到 `entropy_coef_end`**（默认 0.0）。
  2) 训练循环在每次 `update` 前推进退火，并把当前 `entropy_coef` 写进 `train_log.csv`。
  3) 配置：`entropy_coef: 0.01` / `entropy_coef_end: 0.0` / `entropy_anneal_start: 0.25`；
     `entropy_coef_end` 设为 `null` 即关闭退火。
- **测试**：新增 `EntropyAnnealingTests` 2 项（保持段 + 衰减到 0 的具体数值点；未设置时关闭）。
  全量 **147 项**，仍只有 2 个改动前即存在的失败。
- **回滚方法**：`git revert <本提交 SHA>`，或把 `entropy_coef_end` 设为 `null`。

### 55. 方向 1 结果：**奖励是四者中最好的，但排序指标没有改善** 方向 1 结果：**奖励是四者中最好的，但排序指标没有改善**
- **运行**：`run_attn_v6`（100 轮）+ `order_attn_v6`（10 实例 × 120 顺序 × 2-opt）。
- **10 实例顺序参照**：

  | 指标 | **候选注意力@100** | 子节点摘要@100 | 无摘要@100 | flat@100 |
  | --- | --- | --- | --- | --- |
  | 策略均值 | **−23.16** | −23.40 | −23.75 | −23.61 |
  | gap-to-best | **2.33** | 2.57 | 2.93 | 2.78 |
  | **Kendall τ** | +0.04 | **+0.08** | −0.06 | −0.02 |
  | beats% | **69%** | 60% | 54% | 58% |
  | **位置 0 就错** | **6/10** | **6/10** | 7/10 | 7/10 |

  **奖励侧是四者中最好的**（策略均值、gap、beats% 都最优），
  **但排序侧没有改善**：τ 从 +0.08 退到 +0.04，`位置 0 就错` 仍是 6/10。
  也就是说：**跨候选注意力让策略拿到了更高的分，但不是通过「更好的排序」拿到的。**
- **不同地块数上不一致**：
  - 5 地块（10 实例参照）：−23.16，四者最好
  - **10 地块（20 实例配对）：−23.84，比子节点摘要的 −23.45 更差**
  - 固定场景：5 地块 −22.19（略好）、10 地块 −22.61（更差）、**20 地块 −23.98（明显更好，
    对照 −24.96 / flat@400 −25.59）**
- **四次结构尝试在 τ 上的总账**：flat −0.02 → 层次化 −0.06 → +子节点摘要 **+0.08** →
  +候选注意力 +0.04。**基本原地踏步**，而 flat@400（4 倍训练）是 +0.16。
  必须承认：**改结构到目前为止没有解决排序。**
- **新证据：critic 的 `explained_variance` 明显退化**（同前 100 轮均值）：

  | run | explained_variance | sampled reward |
  | --- | --- | --- |
  | flat | **+0.659** | −27.03 |
  | 层次化（无摘要） | +0.383 | −27.00 |
  | 层次化 + 子节点摘要 | +0.467 | −26.93 |
  | 候选注意力 | +0.375 | −26.85 |

  在**reward 水平几乎相同**的情况下，层次化变体的 V(s) 拟合明显更差 →
  advantage 更噪 → 延迟的排序收益更不可能被看见。
  **已排除一个机制**：actor 与 critic 的梯度裁剪是**各自独立**的
  （`ppo.py` 里两次 `clip_grad_norm_`，分别作用于各自的 optimizer），
  所以不是「actor 变大把 critic 的步长挤小」。EV 与 entropy 同向变化，
  更像是「探索更强 → 回报方差更大」的症状，而非根因。**这一点尚未定论。**
- **结论**：奖励已在四者中最好，但排序仍未被解决。剩余的结构性选项是**方向 3**
  （学到的地块间转移代价 + 可微单步 Bellman），它是唯一能**把非近视性做进结构**的改法。

### 54. 方向 1：候选集合自注意力（跨候选交互） 方向 1：候选集合自注意力（跨候选交互）
- **文件**：修改 `coverage_env/rl/decoder/hierarchical_decoder.py`、
  `coverage_env/rl/decoder/action_decoder.py`、`coverage_env/config/default.yaml`、
  `coverage_env/tests/test_hierarchical_decoder.py`。
- **针对的诊断（`docs/ordering_diagnosis.md` §3.3）**：打分是**逐点**的
  `score_i = f(context_i)`，候选之间**没有任何交互**，唯一共享的信息是池化的 `z_G`
  （对所有候选完全相同）。而排序是**集合级**选择 —— 「去 A 而不是 B」需要把 A、B 放进
  同一个比较上下文里。这是「信息不缺、训练不缺，缺比较机制」这一诊断的直接对症改动。
- **变更**：
  1) 新增 `CandidateSetAttention`：把候选向量 `[z_F, z_entry, z_exit]`（3H）投影到 H，
     做**一轮多头自注意力**（`nn.MultiheadAttention`，4 头，`key_padding_mask=~mask`），
     残差 + LayerNorm 得到每个候选的**上下文向量**。被掩码的候选恒为零向量，
     避免不可行动作通过注意力泄漏显得有信息量。
  2) 该上下文注入三级 head：entry/exit head 直接用自己那一行；地块 head 用
     **该地块所有候选的 max-pool**（与子节点摘要同样的池化方式）。
  3) 配置开关 `rl.decoder.candidate_attention`（默认 `true`）+ `attention_heads`。
     关闭时**所有 head 的输入维度不变**，是一个干净的 A/B 开关。
- **关键测试（直接钉住这条性质）**：
  - `test_candidate_scores_depend_on_other_candidates`：扰动**一个地块**的候选，
    要求**另一个地块**的候选概率变化。两者处于**不同的 segment-softmax 组**，
    所以变化不可能来自共享的分母，只能来自跨候选注意力。
  - `test_flag_off_restores_pointwise_scoring`：关闭开关后，同样的扰动**不得**影响
    另一个地块的候选 —— 确认开关能干净回退到旧行为。
- **测试**：全量 **145 项**，仍只有 2 个改动前即存在的失败。
- **回滚方法**：`git revert <本提交 SHA>`，或把 `rl.decoder.candidate_attention` 设为 `false`。

### 53. 子节点摘要生效：**每一项排序指标都变好**，但幅度有限 子节点摘要生效：**每一项排序指标都变好**，但幅度有限
- **运行**：`run_hier_v5`（100 轮）+ `order_hier_v5`（10 实例 × 120 顺序 × 2-opt）。
- **10 实例顺序参照（同轮次对照）**：

  | 指标 | **子节点摘要@100** | 层次化@100(无摘要) | flat@100 | flat@400 |
  | --- | --- | --- | --- | --- |
  | 策略均值 | **−23.40** | −23.75 | −23.61 | −22.79 |
  | gap-to-best | **2.57** | 2.93 | 2.78 | 1.96 |
  | Kendall τ | **+0.08** | −0.06 | −0.02 | +0.16 |
  | beats% | **60%** | 54% | 58% | 74% |
  | 2-opt 闭合 | 99% | 97% | 100% | 100% |
  | 位置 0 就错 | **6/10** | 7/10 | 7/10 | 7/10 |

  **同轮次（都是 100 轮）对比下，子节点摘要在每一项指标上都最好**，
  而且是唯一把「位置 0 就错」从 7/10 降到 **6/10** 的改动 ——
  说明它确实修好了「地块决策看不到边的代价」这个信息缺口。
- **20 实例配对评估**：`greedy −23.45 (+4.37 ± 0.36)`，
  对照 flat@100 **−24.28**、flat@400 **−23.11** ——
  **100 轮就超过了 flat 的 100 轮（+0.83），并接近 flat 的 400 轮**。
- **但幅度有限，且出现一个值得警惕的行为变化**：
  - 最近地块率从 flat@400 的 60.1% 升到 **77.5%**，`实走/最近` 从 1.19× 降到 **1.07×**
    —— 模型**更倾向「就近走」**了。原因可解释：子节点摘要让「进门代价」主导地块分数，
    而进门代价与「离得近」高度相关。而「就近走」的 τ 本来就低（它是固定规则）。
  - τ 仍只有 **+0.08**（flat@400 是 +0.16），离「会排序」还很远。
- **剩余空间（同一批 10 实例）**：质心 TSP 专家 **−21.32**，策略 **−23.40** → **差 2.08**。
  这比「策略 vs 穷举最优」的 2.57 小，但远大于「TSP vs 穷举最优」的 0.49。
  也就是说：**2.08 分是「靠排序可拿、但结构改动拿不到」的部分。**
- **结论**：
  1) 你的架构直觉是对的，**信息缺口补上后指标确实全线变好**，这个修复应当保留。
  2) 但**结构改动只能拿到一小部分**：两次结构性尝试（层次化本身、子节点摘要）合计只把 τ
     从 −0.02 推到 +0.08。剩下 2.08 分靠继续改结构很难拿到 —— 因为 PPO 的 bandit 反馈无法
     从 sd≈2.6 的噪声里提炼出「延迟 2 分」的顺序信号。
  3) 下一步应采用**外部监督**（质心 TSP 作廉价专家做模仿学习），目标是让 τ 从 +0.08 往
     TSP 的水平靠，对应 reward 从 −23.40 往 −21.32 靠。

### 52. 层次化解码补上「父级看得到子节点」：地块 head 不再对边的代价视而不见 层次化解码补上「父级看得到子节点」：地块 head 不再对边的代价视而不见
- **文件**：修改 `coverage_env/rl/decoder/hierarchical_decoder.py`、
  `coverage_env/tests/test_hierarchical_decoder.py`。
- **问题（条目 51 负面结果的根因）**：层次化解码只实现了**单向**依赖
  `p(entry|field)`、`p(exit|field,entry)`，但**地块 head 的输入里一条边信息都没有**：
  `field_head([z_F, z_G, remaining])`。也就是说「去哪个地块」是在**不知道这个地块的门
  好不好进**的情况下决定的。而 flat 解码器的候选上下文是 `[z_F, z_entry, z_exit, z_G]`，
  这条信息本来是有的 —— 我在拆分时把它**弄丢了**。这正好解释了层次化为什么**没有变好**：
  梯度通路变干净了，但决策依据少了一块，两者抵消。
- **变更**：
  1) 新增 `segment_max`（按段做 max-pool，忽略被掩码的项），把**该地块所有可行
     `(entry, exit)` 候选的 `z_entry`/`z_exit` 取最大池化**，经 `child_projection`
     （`2H → H`）压成一个 H 维「子节点摘要」，拼进地块 head 的输入。
     用 **max** 而不是 mean：地块决策关心「我能不能便宜地进去」，对应**最优**子节点。
  2) `entry_head` 同样加入**该 entry 之下所有 exit 的池化摘要**
     （「这个门进去以后好不好出来」）。
  3) 摘要维度是 H（不是 14 个变体），所以**不会把稀释问题带回来**。
- **新增测试**：`test_parcel_scores_depend_on_the_edges` —— **只扰动某一个地块的**
  entry 槽位（×3），断言 `p(field)` 必须变化。
  注意：**均匀扰动测不出问题**（max-pool 后是常数偏移，softmax 平移不变），
  必须按地块扰动，这条也写进了测试注释。
- **测试**：全量 **143 项**，仍只有 2 个改动前即存在的失败。
- **回滚方法**：`git revert <本提交 SHA>`。

### 51. 负面结果：**层次化解码没有改善排序**；并发现排序本质上是「质心 TSP」，可廉价求解到接近最优 负面结果：**层次化解码没有改善排序**；并发现排序本质上是「质心 TSP」，可廉价求解到接近最优
- **运行**：`run_hier_v4`（层次化解码 + 剩余集合特征，100 轮）、`order_flat100`、
  `order_hier_v4`（各 10 实例 × 120 顺序 × 2-opt）。
- **同轮次（都是 100 轮）的严格对照**：

  | 指标 | **hier@100** | flat@100 | flat@400 |
  | --- | --- | --- | --- |
  | 策略均值 | −23.75 | −23.61 | −22.79 |
  | gap-to-best | 2.93 | 2.78 | 1.96 |
  | Kendall τ | **−0.06** | **−0.02** | +0.16 |
  | beats% | 54% | 58% | 74% |
  | 2-opt 闭合 | 97% | 100% | 100% |
  | 位置 0 就错 | **7/10** | **7/10** | **7/10** |

  **层次化解码（条目 49）在排序上完全没有改善**，甚至略差（差异在噪声内）。
  我的假设「把地块决策从 1/14 的稀释里解放出来就能学会排序」是**错的**。
- **为什么错**：梯度通路变干净了，但**信号本身没有变强**。排序的收益（约 2 分）与
  单局 reward 的波动（sd 2.5~3.0）同量级，靠 PPO 的 bandit 反馈很难从中提炼出
  「顺序」这个延迟、全局的决策。
- **真正有用的发现：排序 ≈ 质心上的 TSP，而且它能做到接近最优。**
  用「从 depot 出发的最近邻 + 质心距离上的 2-opt」这一**纯几何**方法（毫秒级，无需训练）：

  | 方法 | 10 实例均值 |
  | --- | --- |
  | 穷举最优（120 顺序，真实环境重放） | **−20.83** |
  | **质心 NN + 2-opt（纯几何，廉价）** | **−21.32** |
  | 训练后的策略 | −22.79 |
  | 最近地块启发式 | −24.30 |

  - **质心 TSP 只差穷举最优 0.49**（约 2%），却**比训练后的策略好 1.47**、
    比最近地块好 2.98，并且在 **10/10** 个实例上优于穷举中位顺序。
  - 含义：**排序这个子问题几乎就是一个纯 TSP** —— entry/exit 选择与强制补给对顺序价值
    的贡献很小。这同时解释了为什么「加大网络/改梯度通路」没用：**缺的不是容量或通路，
    而是「顺序」这个信息的来源**。
- **对「怎么改模型」的结论（修正条目 51 之前的判断）**：
  1) 改解码器结构（层次化/梯度通路）**无效** —— 已被同轮次 A/B 否定。
  2) 正确杠杆是**给排序提供外部监督**：用质心 TSP 作为**廉价专家**做**模仿学习**
     （在 field head 上加一项 `−α·log p_field(field_expert)` 的辅助 CE 损失），
     expert 每步只需 O(n²)，n ≤ 20，开销可忽略。
  3) 若一步打分器学不会 2-opt 版 TSP 的下一步（因为 2-opt 的最优起点依赖整个剩余集合），
     那才是上**候选集合自注意力**（原 #2）的时机 —— 届时有了明确的「学不会」的证据。
- **注意**：质心 TSP 在此只作为**专家/参照**；它是纯几何的，用的是策略本身也能看到的质心信息，
  不是特权信息。

### 50. 10 实例顺序参照基线：**τ ≈ +0.16（几乎没有排序能力）**，且 **8/10 第一个地块就选错** 10 实例顺序参照基线：**τ ≈ +0.16（几乎没有排序能力）**，且 **8/10 第一个地块就选错**
- **文件**：`coverage_env/rl/evaluation/order_reference.py`（枚举去重：
  `exhaustive_reference` 同时返回最优顺序，2-opt 分支不再重复枚举 120 次）。
- **为什么扩到 10 个实例**：条目 47 只有 3 个实例，τ 是 +0.20 / −0.60 / +0.80 —— 样本太少，
  极易被噪声误导（这个会话里已经栽过几次）。
- **基线（flat 解码 `run_long_v3/ckpt_update_400`，5 地块，每实例穷举 120 种顺序 + 2-opt）**：

  | 指标 | 均值 | 中位 | 范围 |
  | --- | --- | --- | --- |
  | 策略 reward | −22.79 | — | — |
  | 穷举最优 | −20.83 | — | — |
  | 最近地块启发式 | −24.30 | — | — |
  | **gap-to-best** | **1.96** | 1.73 | 0.38 ~ 3.84 |
  | **Kendall τ** | **+0.16** | +0.10 | −0.60 ~ +1.00 |
  | **beats%** | 74% | 81% | 11% ~ 97% |
  | **2-opt 闭合率** | **100%** | 100% | 10/10 实例全 100% |
  | **首次分歧位置** | — | — | **8/10 在位置 0** |

- **三条可靠结论**：
  1) **τ ≈ +0.16** —— 策略顺序与最优顺序**基本不相关**（随机排列的期望是 0）。之前「策略不
     会排序」的判断现在有 10 个样本支撑，不再是 3 个样本的猜测。
  2) **gap ≈ 1.96**（约为 reward 幅度的 8.6%），且 **2-opt 在 10/10 上全部闭合 100%** ——
     排序收益是**纯顺序可达**的，这一点也稳定了。
  3) **8/10 的实例在第一个地块就选错** —— 错误集中在**起点**。这是最有价值的发现：
     「先走哪个」是**最需要前瞻**的决策（它决定整个环游的走向），而单步打分器恰恰做不了前瞻。
     这也解释了为什么错误类型那么分散（起点错→整条链看起来都错；起点对→只错收尾）。
- **补充**：策略在 8/10 个实例上优于「最近地块」启发式（均值 −22.79 vs −24.30），
  所以它学到的确实不是纯就近；但它离「会排序」还很远。
- **对后续改动的意义**：`#1 层次化解码` 正是针对这一点的实验 —— field head 拿到自己的梯度后，
  「起点」这个决策才有机会被学好。验收时**最敏感的指标是 τ 与首次分歧位置**，
  其次才是 gap 与 2-opt 闭合率。

### 49. 层次化解码：`p(field) · p(entry|field) · p(exit|field,entry)`（+ 剩余集合特征） 层次化解码：`p(field) · p(entry|field) · p(exit|field,entry)`（+ 剩余集合特征）
- **文件**：新增 `coverage_env/rl/decoder/hierarchical_decoder.py`、
  `coverage_env/tests/test_hierarchical_decoder.py`；修改
  `coverage_env/rl/decoder/action_decoder.py`、`coverage_env/config/default.yaml`、
  `coverage_env/tests/test_training.py`。
- **动机（条目 47/48 的实测证据）**：动作空间是 `(field, entry, exit)` 的**乘积空间**。实测一步有
  **84 个候选 / 5 个地块 / 20 个 `(field, entry)` 组**，即每个地块约 **14 个** entry/exit 变体。
  而 entry/exit 直接决定**当步**的飞行距离（即期奖励），地块顺序的收益是**延迟**的
  —— 于是「选哪个地块」只占输出分布的约 1/14，梯度大部分被「把进/出口选对」吃掉。
  而 2-opt 实验已证明**进/出口已经够好、剩下 1.5~3.8 分全在顺序上**。
- **变更**：
  1) 新增三级解码 `p(field) · p(entry|field) · p(exit|field,entry)`，三个独立 head 分别读
     action embedding 的不同槽位（`z_F` / `z_F+z_entry` / `z_F+z_entry+z_exit`），
     因此 entry head 看不到 exit 选择、field head 两者都看不到。
  2) 三级各自归一：level 1 是**跨地块的单次 softmax**（5 路）；level 2 在
     **每个地块内部**对 `(field, entry)` 组归一；level 3 在**每个 `(field, entry)` 内部**归一。
  3) **新增剩余集合特征**（每候选 4 维，`remaining_set_features`）：到剩余地块质心的距离、
     到最远剩余地块的距离、剩余比例、剩余集合直径。这些**只从图里算**（`x_field[:,4]` 是
     `remaining_ratio`、`x_field[:,5:7]` 是归一化质心），所以 **replay 安全**。
     动机：池化的全局上下文只有两两距离的聚合统计，field head 无法知道「这个候选是挨着
     剩下的活、还是孤零零在一边」。
  4) 配置开关 `rl.decoder.hierarchical_decoding`（默认 `true`），flat 路径完整保留以便 A/B。
  5) `forward` 与 `forward_batched` 改为**共用一个 `_assemble_output`**（此前是两段复制的
     打分代码，有悄悄分叉的风险）。
- **为什么这是精确重参数化而不是近似**（已在测试里验证）：把三级条件概率相乘成联合向量
  `action_distribution` 后，① 联合仍**严格归一**（每级都是合法的条件分布），所以
  `sample_action`/`greedy_action`/`top_k_actions` 与 PPO 的 log-prob 查表**全都不用改**；
  ② 联合熵**精确等于** `H(F)+H(E|F)+H(X|F,E)`，所以 `entropy_coef` **不需要重新标定**。
- **测试**：新增 6 项 —— 联合归一且掩码外为 0、`p_field` 归一且不被单个地块吞掉（守着一个
  真实 bug：把 level 1 写成 per-parcel segment softmax 会让每个地块概率恒为 1）、
  联合等于三级乘积、**熵与链式法则一致**、`forward` 与 `forward_batched` 一致、flat 路径仍可用。
  全量 **141 项**，仍只有 2 个改动前即存在的失败。
- **顺带发现（正确的数学行为，已写入注释）**：某一级只有一个可行子节点时该级退化
  （概率恒 1、梯度为 0）。例如只有 1 块未完成地块时 `p_field ≡ 1`、field head 拿不到梯度。
  `test_ten_episode_training_smoke` 用的正是 1 地块配置，因此它改断言**整个 actor 的参数**是否
  更新，而不是盯某个 head。
- **回滚方法**：`git revert <本提交 SHA>`，或把 `rl.decoder.hierarchical_decoding` 设为 `false`
  （后者只回滚解码方式，不回滚剩余集合特征与重构）。

### 48. 2-opt 后处理验证：排序空间的那 1.5~3.8 分**完全可以拿到（100% 闭合）** 2-opt 后处理验证：排序空间的那 1.5~3.8 分**完全可以拿到（100% 闭合）**
- **文件**：修改 `coverage_env/rl/evaluation/order_reference.py`（新增 `policy_order`、
  `local_search`、`--two-opt`）。
- **做法**：取策略**实际访问的地块顺序**作起点，在「**固定 entry/exit 规则 + 真实环境重放一整局**」
  这个目标函数上做局部搜索 —— 邻域同时含 **2-opt 段反转**与 **or-opt 单点移动**
  （后者必要：该代价非对称，受 entry/exit 选择与强制补给影响，仅反转效果较弱）。
  搜索直接用 `score_order` 打分，所以每一步都是真实可达的分数。
- **结果（ckpt_400，5 地块，与条目 47 同一实例）**：

  | seed | 穷举 best | 策略 | gap | **2-opt 后** | **闭合率** |
  | --- | --- | --- | --- | --- | --- |
  | 1005 | −19.84 | −21.40 | 1.55 | **−19.84** | **100%** |
  | 1006 | −17.66 | −20.67 | 3.00 | **−17.66** | **100%** |
  | 1007 | −25.95 | −29.78 | 3.84 | **−25.95** | **100%** |

  三个实例上 2-opt 都**正好达到穷举最优** —— 排序空间里的那部分收益是**纯顺序可达的**，
  不需要改网络结构、不需要再训练。
- **两条含义**：
  1) **实践中立即可得**：把 2-opt 作为确定性后处理挂到策略输出上，就能拿到 **1.55~3.84 分
     （约为 reward 幅度的 7%~15%）**，成本只是每局几十次环境重放（5 地块）。
  2) **但「让策略自己会排序」是另一个问题**：条目 47 显示策略在 120 种顺序里的分位在
     88%/11%/66% 剧烈波动 —— 它没有系统排序能力。而 2-opt 已经把这部分收益**确定性拿到**了，
     所以「为排序改网络结构」的**额外收益上限被锁死在 1.5~3.8**，除非目标是
     「不依赖后处理 / 可扩展到更大规模」。
- **结论**：排序的**收益是真的、也已经可拿到**；是否值得为此改模型，取决于是否需要
  端到端、可扩展的方案，而不是收益本身。

### 47. 用地块顺序穷举建立更强参照：**排序还有 1.6~3.8 分空间，且策略没有系统排序能力** 用地块顺序穷举建立更强参照：**排序还有 1.6~3.8 分空间，且策略没有系统排序能力**
- **文件**：新增 `coverage_env/rl/evaluation/order_reference.py`。
- **动机**：此前唯一的参照是「最近地块」启发式，而训练后的策略已经**超过**它（条目 44/46），
  所以**我们已不知道还剩多少空间**。这是本会话里最有效的方法论（当初正是「最近地块」这个参照
  暴露了 actor 看不到位置）。
- **做法**：5 地块 → **120 种顺序全枚举**，每种顺序都**在真实环境里重放一整局**
  （`randomize_each_reset=False`，同一实例），entry/exit 用**固定规则**选择：
  最小化 `dist(UAV, entry) + dist(exit, 下一个目标)`。因为规则对所有顺序一致，
  比较就只关于「顺序」。
- **关键的方法学修正（差点报错数据）**：第一版**没有要求任务完成** —— 而单次访问未必能覆盖完
  一块地（workload 由环境选），于是「少干活」的顺序反而得分更高（reward 只按路程/面积算，
  不按覆盖率加权；未完成的局还省掉了终局回程）。加了「剩余工作用同一规则贪心补完、且必须
  `mission_complete`」之后，seed 1006/1007 的「最优」立刻从 −13.76/−19.79 变成 −17.66/−25.95。
- **结果（ckpt_400，5 地块，同一实例三方对比）**：

  | seed | 120 顺序 worst | median | **best** | 策略 | 最近地块 | **策略 gap** | **策略 beats%** |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 1005 | −25.55 | −22.94 | **−19.84** | −21.40 | −22.88 | **1.55** | **88%** |
  | 1006 | −21.67 | −19.72 | **−17.66** | −20.67 | −21.99 | **3.00** | **11%** |
  | 1007 | −37.13 | −30.76 | **−25.95** | −29.78 | −33.38 | **3.84** | **66%** |

  `beats%` = 策略优于全部 120 种顺序中的多少比例。
- **结论**：
  1) **排序空间是真实存在的**：最优顺序比策略好 **1.55 / 3.00 / 3.84**（约为 reward 幅度的
     7% / 15% / 13%）。而且这是**固定 entry/exit 规则下的可达值**，只是真实最优的**下界**，
     真实空间可能更大。
  2) **但策略没有系统的排序能力**：它在 120 种顺序里的分位在 **88% / 11% / 66%** 之间剧烈
     波动 —— 同一个策略在一个实例上优于 89% 的顺序，在另一个上却差于 89% 的顺序。
     「有时很好、有时很差」正是「策略在按局部启发走、而非真正规划顺序」的表现。
  3) 策略仍稳定优于「就近走」启发式（−21.40 vs −22.88 等），说明它学到的不是纯就近；
     但它也远没有到「会排序」的程度。
- **对下一步的含义**：**排序是值得投入的方向**（不是加训练轮次 —— 条目 46 已证明 100~250 轮
  就收敛）。要做的是给策略一个能表达全局顺序的结构（例如剩余地块的两两距离矩阵、
  或 pointer/排序式解码），而不是继续改单步表示。

### 46. 长训练（400 轮）结果：**约 100~250 轮即收敛**，继续训练不再有可测收益 长训练（400 轮）结果：**约 100~250 轮即收敛**，继续训练不再有可测收益
- **运行**：`run_long_v3/`，400 轮 from scratch（连片农田 + 规则化 depot + 完整 UAV 泛化），
  `seed 42`、4 卡 DDP、exit 0、4 rank checksum 一致 = 1228.598320，checkpoint 每 50 轮。
- **训练日志（50 轮 block 均值，sampled reward）**：

  | block | reward | entropy | expl_var |
  | --- | --- | --- | --- |
  | u1-50 | −28.21 | 4.179 | 0.612 |
  | u51-100 | −25.84 | 3.758 | 0.706 |
  | u101-150 | −25.70 | 3.724 | 0.743 |
  | u151-200 | −26.11 | 3.792 | 0.722 |
  | u201-250 | −25.84 | 3.613 | 0.701 |
  | u251-300 | −25.63 | 3.392 | 0.772 |
  | u301-350 | −25.00 | 3.383 | 0.793 |
  | u351-400 | −25.66 | 3.407 | 0.684 |

  **从第 100 轮起就稳定在 −25.6 ~ −26.1 之间**，后 300 轮没有趋势性下降。
- **20 个固定实例的可靠评估**（`probe_policy_metrics`，比单实例的 `policy_paths` 稳得多）：

  | ckpt | greedy | 配对 delta vs 未训练 | t | 选中最近地块 | 实走/最近 |
  | --- | --- | --- | --- | --- | --- |
  | untrained | −28.40 | — | — | 19.8% | — |
  | 100 | −24.28 | +3.51 ± 0.61 | 5.8 | 57.9% | 1.20× |
  | 250 | −23.67 | +4.30 ± 0.61 | 7.0 | 60.0% | 1.20× |
  | **400** | **−23.11** | **+4.33 ± 0.52** | **8.3** | 60.1% | 1.19× |

  100 → 250 是 **+0.79**（差异 SE ≈ 0.86，不显著），250 → 400 是 **+0.03**（零）。
  行为指标也早已饱和（最近地块率 57.9% → 60.1%）。
- **固定场景的三方对比（ckpt_400，每地块数 1 个实例）**：

  | 地块数 | 未训练 | **ckpt_400** | 最近地块启发式 |
  | --- | --- | --- | --- |
  | 5 | −23.37 | **−21.40** | −22.88 |
  | 10 | −24.09 | **−21.25** | −21.94 |
  | 20 | −30.95 | **−25.59** | −25.98 |

  **三种规模上仍全部优于「就近走」**（+1.48 / +0.69 / +0.39），覆盖 100%、`mission_complete`。
- **结论**：
  1) **这个任务在 ~100–250 轮内就收敛**，加训练时长不是有效的提升手段。
  2) 策略稳定地优于「就近走」启发式，但**「实走/最近」停在 1.19×**（旧分布上曾到 1.04×）——
     说明它**有意偏离纯最近**，而在这个更难（UAV 能力随机 + 可观测）的任务上这种偏离是赚的。
  3) 剩余提升需要**换杠杆**，不是加轮次。
- **注意**：`run_long_v3` 是加入 UAV 泛化后的分布，与 `run_contiguous_v2`（无 UAV 泛化）
  不完全可比。

### 45. UAV 泛化补全：`payload_per_area` 随机化 + 三个消耗率参数变成**可观测** UAV 泛化补全：`payload_per_area` 随机化 + 三个消耗率参数变成**可观测**
- **文件**：修改 `coverage_env/config/default.yaml`、
  `coverage_env/env/instance_generator.py`、`coverage_env/env/environment.py`、
  `coverage_env/rl/decoder/global_state_encoder.py`、
  `coverage_env/rl/decoder/action_decoder.py`、`coverage_env/rl/graph/feature_builder.py`、
  `coverage_env/rl/graph/graph_builder.py`、`coverage_env/rl/encoder/feature_embedding.py`、
  `coverage_env/rl/encoder/hetero_encoder.py`、
  `coverage_env/tests/test_global_context_and_role_embedding.py`、`test_graph_builder.py`、
  `test_uav_graph_node.py`。
- **发现的核心缺口**：`alpha` / `beta`（单位里程/单位面积的能耗与载荷消耗率）**每局都在随机化，
  但完全没有进入任何观测** —— 既不在 `x_uav` 10 维里，也不在 UAV 图节点 6 维里。
  也就是说 agent **看不见自己烧电/烧载有多快**，泛化变成了不可适应的噪声。
- **变更（旧 → 新）**：
  1) 新增 `uav.ranges.payload_per_area`（**0.002–0.004**）。这个参数决定「一份载荷能覆盖多少面积」
     （`payload = payload_per_area × area`），原来固定 0.003，等于把载荷续航固定了。
  2) **可观测化**：`x_uav` **10 → 13** 维、UAV 图节点特征 **6 → 9** 维，两者都追加
     `[alpha, beta, payload_per_area]`（按 `alpha_scale=0.10` / `beta_scale=0.024` /
     `payload_per_area_scale=0.004` 归一化，均取对应 range 上界）。
  3) `GlobalStateEncoder.uav_dim` 10 → **13**；`CoverageGraphEncoder.uav_input_dim` 6 → **9**。
- **测试当场抓到一个真 bug**：`get_state()` 里**没有 `payload_per_area`**，于是
  「UAV 对象」和「state 字典」两个来源算出的特征不一致（`test_uav_rollout_...` /
  `test_rollout_encoding_is_unchanged` 失败）。这会**破坏 replay 一致性** ——
  PPO 重放时用 state 重建特征，拿到的 `payload_per_area` 会是 0。
  已在 `get_state()` 里补齐。
- **有意不动两项（并说明理由）**：
  - `sensor_width`：全仓只有存储与构造，**没有任何行为使用**（死配置），随机化它没有意义；
  - `energy_margin`：只被 **nearest-neighbor 基线**使用，不参与 RL 环境；随机化它只会让
    参照基线本身变化，不利于对比。
  - `num_uav` 仍为 1：动作空间 `CoverageAction(field, entry, exit)` 无法寻址多个 UAV，
    多机是另一个量级的改动。
- **测试**：新增 `test_consumption_rates_are_observable`（12 局：节点的第 6/7/8 维必须等于
  `alpha/beta/payload_per_area` 的归一化值，且三者确实每局变化）；更新 3 处维度断言。
  全量 **135 项**，仍只有 2 个改动前即存在的失败。
- **影响**：`x_uav` / UAV 节点 / critic 输入维度全变，**旧 checkpoint 不兼容，需从头训练**。
- **回滚方法**：`git revert <本提交 SHA>`。

### 44. 新分布（连片农田 + 规则化 depot）上的首个基线：**策略在三种地块数上都超过启发式** 新分布（连片农田 + 规则化 depot）上的首个基线：**策略在三种地块数上都超过启发式**
- **运行**：`run_contiguous_v2/`，100 轮 from scratch（`seed 42`、地块 5~20、4 卡 DDP、
  exit 0、4 rank checksum 一致 = 1061.751273）。
- **训练日志（25 轮 block 均值）**：reward **−28.66 → −25.67**，`entropy` 4.172 → 3.479，
  `explained_variance` 0.609 → 0.782，`ratio_std` 0.154 → 0.218。
- **固定场景上的 greedy 完整评估**（`policy_paths` 工具，同一实例对比三方）：

  | 地块数 | 未训练 | **训练后 ckpt_100** | 最近地块启发式 |
  | --- | --- | --- | --- |
  | 5 | −23.37 | **−22.37** | −22.88 |
  | 10 | −24.09 | **−21.00** | −21.94 |
  | 20 | −30.95 | **−24.95** | −25.98 |

  **训练后相对未训练：+1.00 / +3.09 / +6.00**；**相对启发式：+0.51 / +0.94 / +1.03**
  —— 三种规模上**全部**优于「就近走」，而且覆盖 100%、`mission_complete`、步数 = 地块数 +
  补给次数（5/11/23）。
  这是在**旧散点分布上没做到过的**（那时 20 地块上启发式反而更好，−32.26 vs −31.32）。
- **可视化**：`coverage_env/results/contiguous_v2_trained.png`（训练后）与
  `contiguous_v2_untrained.png`（未训练）。地块现在成 **~500 m 见方的连片块区**、彼此隔田埂，
  depot 在块外一角，路径不再是跨越几公里的长对角线。
- **意义**：把场景改成农业形态之后，**之前被「散点 TSP 性质」掩盖的覆盖规划能力才显现出来**，
  并且策略已经能超过「就近走」这个强基线。
- **注意**：这是新分布下的**首个**基线，此前所有 reward 数字均不可比。

### 43. depot 位置按规则泛化（方向 + 距离），并修掉一个坐标系不匹配 bug depot 位置按规则泛化（方向 + 距离），并修掉一个坐标系不匹配 bug
- **文件**：修改 `coverage_env/env/instance_generator.py`、
  `coverage_env/config/default.yaml`、`coverage_env/tests/test_contiguous_layout.py`。
- **变更（旧 → 新）**：`field_generator.layout.depot_offset_m` 由标量 `150.0` 改为范围
  **`{min: 50.0, max: 400.0}`**；`_depot_position` 的连片分支改为：
  1) 在块区周围抽**任意方向**（`angle ~ U[0, 2π)`）；
  2) 在该射线上**二分**求「到**最近地块**的距离 = 抽到的 standoff」的点
     （`standoff ~ U[min, max]`，48 次二分，用逐地块的 shapely 多边形精确判定）；
  3) 夹到工作区内。
- **原因（两层）**：
  1) **规则退化**：原来是把 depot 放在**块区包围盒的角落 + 固定 150 m**，于是只有 4 个对角方向；
     而地块簇是不规则形状、bbox 远大于簇本身，所以**到最近地块的实际距离在 0~435 m 之间乱跳**，
     甚至可能落在 bbox 内的空角里。
  2) **坐标系不匹配 bug（我引入的）**：环境装配时把 **`fields[0].coordinate_transformer`**
     当作共享坐标系（其原点是 field-1 自己的质心），而我在连片分支里用
     **工作区坐标系**算块区几何和 depot 位置 —— 两者差一个「工作区中心 → field-1 质心」的平移，
     使 depot 被整体错位，实测 standoff 变成 0~679 m。原来的 `_depot_position` 用的是
     `fields[0].coordinate_transformer`，所以旧路径是对的。
     修法：在工作区坐标系里算完点后**经 WGS84 搬到环境将采用的坐标系**
     （`transformer.to_latlon` → `fields[0].coordinate_transformer.to_xy`）。
- **效果（60 局，10 地块，实测到最近地块的距离）**：

  | | 修复前 | **修复后** |
  | --- | --- | --- |
  | 距离范围 | 0 ~ 679 m（不可控） | **71 ~ 395 m** |
  | 落在配置 `[50, 400]` 内 | 51.7% | **100%** |
  | 方向 | 4 个对角（bbox 角落） | **任意方位角** |

- **测试**：`test_depot_sits_just_outside_the_block` 重写为
  `test_depot_standoff_and_direction_generalise` —— 对 8 个实例断言**到最近地块的距离落在
  配置区间内**（±2 m）**且方位角跨度 > 90°**，直接把「按规则泛化」这件事钉住。
  全量 **134 项**，仍只有 2 个改动前即存在的失败。
- **影响**：depot 位置变了，**在此之前跑的训练（含 `run_contiguous_layout` 那一次的早期部分）
  与新分布不可比**，需要重跑。
- **回滚方法**：`git revert <本提交 SHA>`。

### 42. 场景分布改为「连片农田」：连片生长地块池 + 随机抽取（并重算全部位置尺度） 场景分布改为「连片农田」：连片生长地块池 + 随机抽取（并重算全部位置尺度）
- **文件**：修改 `coverage_env/env/instance_generator.py`、
  `coverage_env/config/default.yaml`、`coverage_env/rl/decoder/global_state_encoder.py`、
  `coverage_env/rl/graph/graph_builder.py`、`coverage_env/rl/graph/relation_builder.py`、
  `coverage_env/tests/test_domain_randomization.py`、`test_graph_builder.py`；
  新增 `coverage_env/tests/test_contiguous_layout.py`。
- **原因（条目 41 的可视化暴露的问题）**：原生成器在整个工作区**均匀随机撒点**，导致地块
  又小又散。实测 20 地块：**边界到边界间隙中位 196.7 m**、块区 1328×1359 m、
  **路程 58.6% 是「飞过去」、只有 41.4% 是覆盖**。这更像 TSP 而不是农业覆盖作业 ——
  真实农田里相邻地块共用田埂，飞行只占零头。
- **变更（旧 → 新）**：`field_generator.layout` 新增配置；默认 `mode: contiguous`：
  1) **连片生长**：第一块放在原点，之后每块都**贴着已放置的某一块**、沿随机方向以
     `anchor_radius + self_radius + gap_m` 的距离放置；重叠用**外接半径**做廉价判定，
     失败就换邻居/方向重试（`growth_attempts`）。
  2) **随机抽取**：池子大小 = `num_fields × pool_oversample`（默认 1.5），再用
     `rng.sample` 抽出 `num_fields` 块当作本局实例。这样既保留相邻结构，又让每局实例不同，
     而且抽掉的那部分会留出真实的空档（农场不会每天把每块地都作业一遍）。
  3) 抽中的地块整体**平移到工作区中心**，并重新顺序编号为 `field-1..N`。
  4) **depot 放到块区外侧**（`depot_offset_m`，默认 150 m），像农场总部；原来在工作区里
     随机取点会重新引入多公里通勤。
  5) `mode: scattered` **完整保留**且能复现旧行为（同样的 RNG 抽取顺序），
     旧基线仍可复跑。
- **效果（20 地块，15 实例实测）**：

  | 指标 | scattered（旧） | **contiguous（新）** |
  | --- | --- | --- |
  | 边界到边界间隙（中位） | 196.7 m | **33.0 m** |
  | 块区尺寸 | 1328 × 1359 m | **832 × 723 m** |
  | depot → 最近地块边缘 | 70 m | **377 m**（块外） |
  | 路程：飞行 / 覆盖 | 58.6% / 41.4% | **43.5% / 56.5%** |

- **连带必须重算的位置尺度**（测试 `test_position_channels_are_well_scaled` 当场抓到了）：
  地块挤到 ~800 m 的块里以后，原来的 `position_scale_m=1500` 会把坐标压得过小。
  按新分布实测重定：`position_scale_m` **1500 → 800**（37 实例最大 |质心| 641 m）、
  `uav_distance_scale_m` **3000 → 1200**（最大 UAV→候选距离 902 m）、
  `global_distance_scale_m` **3000 → 1500**（= `d_near_m`，使该特征按构造恰好落在 [0,1]）。
  `DEFAULT_SCALES.position_scale_m` 同步改 800（有测试守着两者一致）。
- **测试**：
  - 新增 `test_contiguous_layout.py` 6 项：地块**相邻**（最近间隙中位 < 80 m 且 > 0）、
    块区紧凑（20 块 < 1400 m）、`scattered` 仍可复现旧布局、**depot 在块外**、
    不同种子给出不同实例、地块数与编号正确。
  - `test_domain_randomization` 里 3 个 patch `_sample_center` 的放置重试测试改为**显式指定
    scattered 模式**（连片模式不用 `_sample_center`，否则 patch 不生效）。
  - `test_position_channels_are_well_scaled` 的判据从「坐标均值绝对值」改为
    「**跨地块的坐标标准差**」—— 块区居中于原点后均值不再有代表性，而真正要看的是
    坐标通道有没有足够的变化幅度。
  - 全量 **134 项**，仍只有 2 个改动前即存在的失败。
- **重要影响**：这是**任务分布的改变**，此前所有 reward 数字（−32.99 / −33.35 / −33.86 /
  −40.00 / 启发式 −34.50）**全部作废、不可比**，需要重新建立基线与训练。
  reward 量级也会变化（路程/总面积下降）。
- **回滚方法**：`git revert <本提交 SHA>`，或把 `field_generator.layout.mode` 设为 `scattered`
  （后者只回滚分布，不回滚尺度）。

### 41. 新增训练后「贪心完整路径规划」可视化工具（固定场景、不同地块数） 新增训练后「贪心完整路径规划」可视化工具（固定场景、不同地块数）
- **文件**：新增 `coverage_env/visualization/policy_paths.py`。
- **用法**：
  ```
  PYTHONPATH=. .venv/bin/python -m coverage_env.visualization.policy_paths \
      --checkpoint coverage_env/results/<run>/ckpt_update_100.pt \
      --field-counts 5 10 20 --out coverage_env/results/<run>/paths.png
  ```
  同时在 stdout 打印一张表（reward / coverage / steps / resupplies / termination reason），
  所以不开图也能读结论。
- **功能**：在**固定的**测试场景（`num_fields ∈ {5,10,20}`，`randomize_each_reset=False`，
  seed 固定）上，用 **greedy 策略**跑完整 episode，并与**最近地块启发式在同一个实例上**并排绘制。
  每个面板画出：地块轮廓与编号、depot、UAV 起点、**按访问顺序着色的飞行路径**、
  entry 点的**访问序号**、**自动补给的回程**（红色点线）、**终局返回**（灰色虚线）。
- **目的**：把「策略是否合理」从数字变成一眼可见的判断。数值指标（配对 greedy）只能说明
  「好多少」，看不出**顺序是否绕路**；而 5 地块这种小场景的总路程对顺序极其敏感，
  画出来就能直接看出交叉和折返。
- **首次运行的读数（`run_uav_node_scale_fix/ckpt_update_100.pt`，见
  `coverage_env/results/run_uav_node_scale_fix/paths_newscale.png`）**：

  | 地块数 | 策略 | reward | coverage | steps | 补给 | 终止 |
  | --- | --- | --- | --- | --- | --- | --- |
  | 5 | greedy | −38.92 | 100% | 5 | 0 | mission_complete |
  | 5 | 最近地块 | −39.00 | 100% | 5 | 0 | mission_complete |
  | 10 | greedy | **−29.79** | 100% | 11 | 1 | mission_complete |
  | 10 | 最近地块 | −33.84 | 100% | 11 | 1 | mission_complete |
  | 20 | greedy | −32.26 | 100% | 24 | 4 | mission_complete |
  | 20 | 最近地块 | **−31.32** | 100% | 24 | 4 | mission_complete |

  **读出来的三件事**：
  1) 三个场景全部 **100% 覆盖、`mission_complete`** —— 策略确实完成了任务，不是靠"少干活"拿分。
  2) **5 地块场景暴露了顺序问题**：greedy 的访问顺序是 3→1→4→2→5，轨迹**先下、再上、再上、
     再大幅折回到最下方、最后向左**，肉眼可见地大量交叉。10 地块上策略明显优于启发式
     （−29.79 vs −33.84），20 地块上反而略差（−32.26 vs −31.32）—— 说明**两者都只是
     "近似贪心排序"，谁更好取决于实例**，而不是策略学会了更好的全局顺序。
  3) **补给回程（红色点线）在地图上很长且位置尴尬**：它由环境强制触发（`step()` 在
     所有动作都不可行时自动返回 depot），但**触发位置取决于策略的覆盖顺序**，
     而回程距离是计入 reward 的。所以顺序选择会间接决定这部分成本。
- **结论**：可视化把「数字上看不出差别」的问题变成了可见问题 —— **剩余的低效主要在
  "跨地块的全局顺序"，而不是"空间感知"**。这与条目 38/40 观察到的
  「最近地块率与收益不单调」以及「三种位置表示最终性能打平」是一致的。

### 40. 尺度校正后的 arm 1 重跑：训练轨迹明显变好，但**最终性能无法与其它方案区分** 尺度校正后的 arm 1 重跑：训练轨迹明显变好，但**最终性能无法与其它方案区分**
- **运行**：`run_uav_node_scale_fix/`，从零训练 100 轮（全新架构，旧 checkpoint 不兼容），
  `seed 42`、地块 5~20、4 卡 DDP。
- **训练日志（sampled reward，25 轮 block 均值，前 100 轮）—— 这是方差最低的比较**：

  | block | **新尺度** | 旧尺度 | 显式距离 |
  | --- | --- | --- | --- |
  | u1-25 | **−42.97** | −43.34 | −43.37 |
  | u26-50 | **−40.03** | −41.37 | −40.86 |
  | u51-75 | **−36.50** | −38.92 | −38.70 |
  | u76-100 | **−35.65** | −37.99 | −36.32 |

  **新尺度在每个 block 都最好**，末端领先旧尺度 **2.34**、领先显式距离 **0.67**。
  这说明「把本局机型信息从 0.02 宽的窄带恢复到 0.32 宽」确实带来了持续的训练收益。
- **20 个固定实例的 greedy 评估（ckpt_100）**：

  | 架构 | greedy 均值（绝对，可直接比较） | sd |
  | --- | --- | --- |
  | 旧尺度 arm 1 | **−32.99** | 3.79 |
  | 显式距离 | −33.35 | 4.65 |
  | 新尺度 arm 1 | −33.86 | 4.73 |
  | 坐标@1500 | −40.00 | 3.98 |

  前三者跨度只有 **0.87**，而 20 实例的配对 SE 约 1.0~1.4 —— **统计上无法区分**。
  行为指标上新尺度更好（实走/最近 **1.05×** vs 旧尺度 1.16×、显式距离 1.04×），
  但「选中最近地块」率反而略低（70.1% vs 74.4%）。
- **方法学更正（重要）**：本条目之前的报告里，我一直用「**各自架构未训练基线之上的配对 delta**」
  来横向比较不同架构（例如「显式距离 +10.32 vs UAV 节点 +9.63」）。**这个比较是无效的** ——
  未训练基线本身随架构与随机初始化波动很大：本次实测三个架构的 untrained greedy 分别是
  **−41.19 / −41.62 / −43.38**（两台随机策略之间就差 2.19，而三个训练后方案的差距只有 0.87）。
  基线噪声把配对 delta 抬高了 1~2 个点，足以颠倒排名。**跨架构比较必须用同一批实例上的
  `绝对 greedy 均值`，不要用配对 delta。**
- **结论（诚实版）**：
  1) **尺度校正本身是正确且有益的**：它把 `max_energy` 通道的动态范围放大 16×，
     训练日志轨迹在每个 block 都更好，末端领先 2.34。这条收益是稳的。
  2) 但在**最终策略性能**上，三种「让 actor 拿到位置信息」的方案
     （显式距离 / 旧尺度图节点 / 新尺度图节点）**落在同一个水平：约 −33.4 ± 1**。
     即**「用哪种表示」对最终性能影响不大；真正起作用的是「actor 到底有没有位置信息」**。
  3) 坐标路线（−40.00）**远在其后**，因为它没能真正让 actor 用上位置信息。
- **对后续方向的含义**：既然三种可用表示在最终性能上打平，**继续在这条表示轴上投入的边际收益很低**。
  剩余空间更可能在**更高层的决策**（跨地块全局顺序、能量/补给规划）—— 这也与条目 38 观察到的
  「最近地块率与收益不单调」一致。
- **回滚方法**：本条目仅为文档。

### 39. 校正 UAV 能力维度的归一化尺度（与 `uav.ranges` 对齐） 校正 UAV 能力维度的归一化尺度（与 `uav.ranges` 对齐）
- **文件**：修改 `coverage_env/config/default.yaml`（`rl.graph` 新增 4 个尺度键）、
  `coverage_env/rl/decoder/global_state_encoder.py`（`DEFAULT_SCALES`）、
  `coverage_env/rl/graph/feature_builder.py`（`UavNodeFeatureBuilder` 默认值）、
  `coverage_env/rl/graph/graph_builder.py`（配置读取默认值）、
  `coverage_env/tests/test_uav_graph_node.py`（新增 3 项测试）。
- **变更（旧 → 新）**：`max_energy_scale` **30000 → 1800**、`max_payload_scale` **100 → 60**、
  `speed_scale` **20 → 10**、`coverage_width_scale` **50 → 12**。
- **原因**：这四个尺度与 `uav.ranges`（域随机化范围：max_energy 1200–1800、
  max_payload 40–60、speed 6–10、coverage_width 8–12）严重不匹配。实测（训练设置
  `randomize_each_reset=True`）归一化后的跨度：

  | 维度 | 旧尺度 | 旧跨度 / sd | 新跨度 / sd | 改善 |
  | --- | --- | --- | --- | --- |
  | `max_energy` | 30000 | **0.020 / 0.006** | **0.323 / 0.099** | **16×** |
  | `coverage_width` | 50 | 0.072 / 0.020 | 0.302 / 0.083 | 4.2× |
  | `speed` | 20 | 0.200 / 0.056 | 0.393 / 0.112 | 2.0× |
  | `max_payload` | 100 | 0.183 / 0.056 | 0.305 / 0.093 | 1.7× |

  最严重的是 `max_energy`：30000 约为实际范围的 **20 倍**，把「本局电池多大」这一维压成
  0.02 宽的窄带（sd 0.006），而同一向量里 `payload_ratio` 的 sd 是 0.315 —— 相差 50 倍。
  这与已修的 `position_scale_m`（10000 → 1500）和 `global_distance_scale_m`（10000 → 3000）
  是**同一类欠尺度问题**。
- **取值原则**：每个尺度 = 对应 `uav.ranges` 的**上界** —— 这是**不截断任何采样值的前提下最小
  的尺度**，因此归一化跨度最大、条件数最好。四个尺度同时影响 **UAV 图节点特征**
  和 `build_uav_feature` 的 10 维 `x_UAV`（后者进 `z_G` 与 critic 输入），三处必须一致。
- **测试**：新增 3 项 —— (a) 每个尺度必须 ≥ 对应 `uav.ranges` 上界且 ≤ 1.5×（既不截断也不过压），
  直接与 `uav.ranges` 绑定，改范围就会报警；(b) `default.yaml` 与 `DEFAULT_SCALES` 四处尺度
  必须一致；(c) 域随机化下能力维的实测跨度必须 > 0.1（防再次被压平）。
  全量 **128 项**，仍只有 2 个改动前即存在的失败。
- **影响**：`x_UAV` 与 UAV 节点特征都变了，**旧 checkpoint 不再兼容，需从头训练**。
  条目 38 里 arm 1 的 +9.63/+7.04 是在**旧尺度**下得到的，如需评估本次校正的收益需重跑。
- **回滚方法**：`git revert <本提交 SHA>`（四处尺度一并回到 30000/100/20/50）。

### 38. UAV 图节点设计的 200 轮终局：**峰值追平手工特征，但长训练更差且不稳定** UAV 图节点设计的 200 轮终局：**峰值追平手工特征，但长训练更差且不稳定**
- **运行**：`run_uav_node/` 从 ckpt_100 续训到 200 轮（exit 0，4 rank checksum 一致 = 1005.017321）。
  续训的理由是「100 轮时仍在上升、尚未饱和」—— **这个判断被结果否定了**（见下）。
- **配对结果（20 实例逐实例，相对本架构未训练基线 −41.19 / 27.9%）**：

  | ckpt | UAV 节点（arm 1） | | | | 显式距离 `49249cc` |
  | --- | --- | --- | --- | --- | --- |
  | | 配对 delta | t | 最近地块 | 实走/最近 | 配对 delta |
  | 25 | +2.57 ± 1.27 | 2.0 | 34.1% | 1.69× | +2.00 |
  | 50 | +6.69 ± 1.03 | 6.5 | 55.9% | 1.23× | +9.79 |
  | 75 | +8.07 ± 1.50 | 5.4 | 63.1% | 1.15× | +9.13 |
  | 100 | **+9.63 ± 1.35** | 7.1 | 74.4% | 1.16× | +10.32 |
  | 150 | +7.30 ± 0.62 | 11.8 | **82.7%** | **1.03×** | +10.01 |
  | 200 | +7.04 ± 0.79 | 8.9 | 75.6% | 1.05× | **+10.33** |

  训练日志（25 轮 block 均值）：UAV 节点 −43.34 → **−36.82**（平台约 −36.2~−37.5）；
  显式距离 −43.37 → **−35.52**（平台约 −35.5）。
- **三条结论**：
  1) **本设计在 100 轮达到峰值 +9.63，与显式距离的 +10.32 基本持平（差 0.69）**，
     即「图原生版」在最佳点上**确实能追平手工特征**。
  2) **但它随后退化**（100 → 150 → 200：+9.63 → +7.30 → +7.04），而显式距离从 50 轮起
     稳定在 **+10.0 ~ +10.3**。所以**手工特征在长训练预算下明显更稳、更强**
     （200 轮处 +7.04 vs +10.33，合并 SE ≈ 1.5，t ≈ 2.2，边际显著）。
     **「100 轮仍在上升」的判断是错的**，它其实已经到顶。
  3) **一个反直觉的分离**：150 轮时「选中最近地块」率最高（**82.7%**）、实走/最近最低
     （**1.03×**，几乎完美贪心），但配对收益反而更低（+7.30）。说明**「永远去最近的地块」
     并不是全局最优** —— 收益还取决于能量/载荷/补给，过度承诺「单步最近」反而有害。
     这与条目 36 观察到的「坐标路线最近地块率 35~38% 时就饱和」是同一条线索的两面。
- **最终建议**：本设计**技术上是成功的**（相对根因、坐标路线都有数量级改进，且泛化性更好），
  但在**当前这个任务**上，**显式 per-action 距离特征仍是更实用、更稳的选择**（+10.33 且稳定）。
  若要继续沿坐标/图路线走，应把重点放在「为何图原生版本长训练会退化」而不是继续加机制。
- **回滚方法**：本条目仅为文档；如需回到显式距离版本，`git revert 5eaf410`。

### 37. 把 UAV 接入为图节点 + 关系边（方案 A：独立 Stage 3「agent-relative 读出」） 把 UAV 接入为图节点 + 关系边（方案 A：独立 Stage 3「agent-relative 读出」）
- **文件**：新增 `docs/uav_graph_node_design.md`、`coverage_env/tests/test_uav_graph_node.py`；
  修改 `coverage_env/rl/graph/feature_builder.py`、`relation_builder.py`、`graph_builder.py`、
  `coverage_env/rl/encoder/feature_embedding.py`、`hetero_encoder.py`、`batched_encoder.py`、
  `coverage_env/visualization/plot.py`、`coverage_env/config/default.yaml`、
  `coverage_env/tests/test_graph_builder.py`、`test_encoder.py`、
  `test_batched_encoder_equivalence.py`。
- **变更（旧 → 新）**：
  1) 统一节点空间由 `[Field, Boundary]` 扩为 **`[Field, Boundary, UAV]`**，UAV 排在最后，
     使 `edge_index - n_field` 这类既有表达式全部不变。UAV 节点 **1 个**（动作空间只能寻址一个 UAV）。
  2) 新增 `UavNodeFeatureBuilder`：6 维**只含状态**（`[energy_ratio, payload_ratio, speed,
     width, E_max, Q_max]`），**不含位置**；过独立的 `uav_mlp`。
  3) 新增关系 `EDGE_UF = 3`（`UAV→Field`）与 `EDGE_UB = 4`（`UAV→Boundary`），边特征均为
     `[dx, dy, dist]`（按 `uav_distance_scale_m` 归一化）。
  4) 新增 **Stage 3 `UavRelativeEncoder`**，在 Stage 2b 之后运行、**只吃 UAV 关系**，
     输出即 `ActionEmbedding` 读取的 agent-relative 嵌入；decoder 输入维度不变（仍 512）。
  5) 尺度：`global_distance_scale_m` **10000 → 3000**；新增 `uav_distance_scale_m: 3000`。
  6) 批处理：`BatchedGraph` 增加 `x_uav_node`/`uav_batch`/`uav_offsets`；`collate_graphs` 的端点
     重映射由二分类改为**三分类**（UAV 在最后，原 `< n_field` 判定会把它误判成 boundary）。
  7) `plot_graph` 补 UAV 边样式与 UAV 节点标记（原先遇到未知 `edge_type` 直接 `KeyError`）。
- **原因**：条目 31 定位的根因是「actor 拿不到 UAV→候选的距离」。两条既有修法里，显式距离
  有效（+10.32）但属人工特征；静态坐标无效（300 轮仅 +1.9~+3.1）。本条目把有效机制**泛化成
  图原生形式**：让**图自己把距离算出来并投递**，而不是在 decoder 上拼一个预计算特征。
- **关键机制（不变量）**：`RelationGATLayer` 的消息是 `source_h + relation_embedding(edge_attr)`，
  且注意力分数也含关系嵌入 —— 所以把 `dist` 放进边特征，距离会作为**显式加项**进入目标节点嵌入。
  而 `_destination_softmax` 是**对目标节点全部入边**做归一化，若把 UAV 边混进 Stage 1，
  一个 Boundary 的 UAV 消息权重会降到约 `1/(K+1)`（K 为跨地块邻居数，通常 5~15）→ 被稀释 6~16 倍。
  **独立 Stage 3 里每个目标恰好只有 1 条入边 → softmax 恒为 1 → 零稀释**，且残差保证
  Stage 1–2 信息不丢。这是选择「独立 Stage 3」而非并入 Stage 1 的决定性理由。
- **测试**：新增 `test_uav_graph_node.py` 6 项 —— UAV 边覆盖 `|F|+|B|` 且都从 UAV 出发；
  **UAV 边注意力恒为 1.0**（零稀释，实测通过）；只移动 UAV 时 **Stage 1–2 注意力逐位不变**
  而最终嵌入必须改变（map-relative / agent-relative 分离）；只把 UAV 边属性乘 0.5（拓扑与所有
  节点特征不变）必须改变 Field 嵌入（距离通道确实到达目的地）；距离通道尺度良好（防欠尺度回归）；
  UAV 节点特征不含位置。另更新 `test_graph_builder`（含 UAV 节点与边方向断言）、`test_encoder`
  （attention_debug 新增键）、`test_batched_encoder_equivalence`（含 UAV 的端点归属与注意力比对；
  单图批仍要求**逐位相等**，多图批因 GEMM 归约顺序放宽到 1e-5 并注明理由）。全量 **125 项**，
  仍只有 2 个改动前即存在的失败；4 卡 DDP 冒烟通过（checksum 一致）。
- **验证结果（`run_uav_node/`，100 轮 from scratch，seed 42，地块 5~20，4 卡 DDP，exit 0，
  4 rank checksum 一致 = 1065.993125）**。全部相对本架构自己的未训练基线
  （−41.19 / 最近地块 27.9%）做 20 实例逐实例配对：

  | ckpt | greedy | sd | 配对 delta | t | 选中最近地块 | 实走/最近 |
  | --- | --- | --- | --- | --- | --- | --- |
  | untrained | −41.19 | — | — | — | 27.9% | — |
  | 25 | −38.42 | 3.95 | +2.57 ± 1.27 | 2.0 | 34.1% | 1.69× |
  | 50 | −34.72 | 4.48 | +6.69 ± 1.03 | 6.5 | 55.9% | 1.23× |
  | 75 | −34.24 | 3.33 | +8.07 ± 1.50 | 5.4 | 63.1% | 1.15× |
  | **100** | **−32.99** | **3.79** | **+9.63 ± 1.35** | **7.1** | **74.4%** | **1.16×** |

  训练日志 block 均值：reward **−43.34 → −37.99**，`entropy` 4.378 → 3.731，
  `ratio_std` 0.131 → 0.215。
- **三条结论**：
  1) **设计成立且效果显著**：100 轮配对 **+9.63（t=7.1）**，最近地块率 27.9% → **74.4%**，
     实走/最近 2.2× → **1.16×**。
  2) **完胜静态坐标路线**：同期（100 轮）坐标路线只有 **+3.05（t=1.9，不显著）/ 28.1% / 1.74×**，
     而且在 ckpt_25/50 还**显著差于自己的未训练基线**（t=−2.8/−2.4）；本设计没有这个破坏性早期阶段。
  3) **基本追平显式距离特征**：显式距离 100 轮为 **+10.32（t=8.3）/ 79.9% / 1.04×**，
     本设计 **+9.63 / 74.4% / 1.16×**，差距仅 **0.69**（约效果的 7%）。
     **而且显式距离在 50 轮已达 +9.79、100 轮基本饱和；本设计 75→100 仍在上升
     （+8.07 → +9.63）**，即**尚未饱和**，继续训练仍有空间。
- **意义**：这与实现前的预期一致 —— 本设计是显式距离的**图原生泛化版**，在当前任务上
  **接近而非大幅超越**。它的价值不在这一项指标，而在于：(a) entry/exit 的选择也自动获得
  UAV 相对几何（显式特征只覆盖 entry，且无学习到的组合）；(b) 未来加 depot / 多 UAV / 障碍
  不需再手工造特征；(c) 距离同时进入**消息内容与注意力分数**，不只是拼上去的一个标量。
- **回滚方法**：`git revert <本提交 SHA>`（会同时恢复 `global_distance_scale_m` 为 10000）。

### 36. 坐标路线终局判定（300 轮）：**决定性劣于显式距离**，尺度不是主因 坐标路线终局判定（300 轮）：**决定性劣于显式距离**，尺度不是主因
- **目的**：条目 35 只跑到 100 轮且趋势仍在上升，不足以判「坐标路线行不行」。本次从
  `ckpt_update_100.pt` 续训到 **300 轮**（`run_coords_scale1500/`，exit 0，4 rank checksum
  一致 = 702.032333），每个检查点用同一套双重指标测量。
- **结果（全部相对各自架构的未训练基线 −41.65 / 24.2% 做配对）**：

  | ckpt | greedy | sd | 配对 delta | t | 选中最近地块 | 实走/最近 |
  | --- | --- | --- | --- | --- | --- | --- |
  | untrained | −41.65 | — | — | — | 24.2% | — |
  | 100 | −40.00 | 3.98 | +3.05 ± 1.61 | 1.9 | 28.1% | 1.74× |
  | 150 | −41.30 | 5.41 | +1.52 ± 1.02 | 1.5 | 32.8% | 1.66× |
  | 200 | −40.15 | 3.95 | +2.31 ± 1.22 | 1.9 | 35.0% | 1.63× |
  | 250 | −38.32 | 5.00 | **+3.10 ± 1.04** | **3.0** | **38.0%** | **1.50×** |
  | 300 | −39.35 | 5.04 | +1.90 ± 1.25 | 1.5 | 35.6% | 1.62× |

  训练日志（50 轮 block 均值）：reward **−43.20 → −40.85（300 轮共 +2.35）**，
  `entropy` 4.262 → 3.625，`ratio_std` 0.136 → 0.327（仍在缓慢上升，未见饱和）。
- **对照（条目 32，100 轮即饱和）**：显式距离 **100 轮就到 +10.32（t=8.3）/ 最近地块 79.9% /
  实走 1.04×**，200 轮 +10.33（已完全饱和）。

  | | 坐标@1500 | 显式距离 |
  | --- | --- | --- |
  | 配对收益 | **+1.9 ~ +3.1（300 轮）** | **+10.32（100 轮）** |
  | 训练日志 sampled reward | +2.35 / 300 轮 | **+8.33 / 200 轮** |
  | 最近地块率 | 35~38%（饱和） | **79.9%** |
  | 实走/最近 | 1.50~1.62× | **1.04×** |
- **终局结论：坐标路线决定性劣于显式距离。**
  1) 用 **3 倍**训练预算（300 vs 100 轮）只拿到 **约 1/3** 的改善；
  2) 行为指标**饱和在 35~38%**，不到显式距离（79.9%）的一半；
  3) 配对收益在 **+1.9 ~ +3.1 之间震荡**，从未接近 +10。
- **尺度缺陷的定位得以澄清**：修尺度确实带来可测收益（条目 35：+0.93 → +3.05，
  动力学也更好：`ratio_std` 0.097→0.183），**但它不是主因** —— 修好尺度并给足 3 倍预算
  仍然追不上。主因是**结构性的**：显式距离把「UAV→地块」的欧氏距离**算好了**，
  「去最近」只是对一列输入取单调函数；坐标路线要求网络**自己学会算欧氏距离**，还要穿过
  3 层 GAT 传下来，而**图上没有 UAV 节点**，UAV 坐标只在全局 `z_G` 里。
  这等于要求 decoder 独自把两个不同来源的量做非线性组合 —— 可表示，但学得极慢。
- **建议**：恢复并保留 `49249cc` 的显式距离；若要继续用坐标，应把它当**增量**而非替代
  （两者信息互补），或引入显式的「UAV 相对地块」关系边（把 UAV 作为图节点接入），
  让距离能被消息传递直接算出来，而不是要求 decoder 反推。
- **回滚方法**：本条目仅为文档；如需恢复显式距离，`git revert 5eaf410` 即可。

## 2026-10-16

### 35. 修正位置尺度（10000 → 1500 m）并复测静态坐标消融
- **文件**：修改 `coverage_env/config/default.yaml`、
  `coverage_env/rl/decoder/global_state_encoder.py`、
  `coverage_env/tests/test_graph_builder.py`。
- **变更（旧 → 新）**：
  1) `rl.graph.position_scale_m`：`10000.0` → **`1500.0`**（管 Field/Boundary 节点中心 +
     图的 global uav/depot 坐标）；
  2) `DEFAULT_SCALES["position_scale_m"]`：`10000.0` → **`1500.0`**（管 `z_G` 里的
     uav/depot 位置）。**两处必须一致**，否则节点中心与 UAV 位置不在同一坐标系；
  3) 新增 2 项测试：`test_position_channels_are_well_scaled`（坐标通道不得被同级特征淹没、
     且必须有实际变化）、`test_graph_and_global_position_scales_agree`（两处尺度一致）。
- **原因**：条目 34 实测静态坐标版本 100 轮完全没有学到空间决策（最近地块率 24.0% ≈
  未训练 25.1%，配对收益 +0.93 不显著），并量化出坐标通道被压缩了约 10 倍。
- **尺度怎么选的（实测，不是猜）**：60 个实例 / 790 个地块的真实 |中心坐标| 最大
  **1253 m**、工作区跨度约 2400 m。候选对比：

  | 尺度 | \|坐标\| 均值 | 被截断比例 |
  | --- | --- | --- |
  | 10000（原值） | 0.045 | 0.00% |
  | 1000 | 0.437 | **6.14%** |
  | **1500（采用）** | **0.290** | **0.00%** |
  | 2000 | 0.219 | 0.00% |
  | 3000 | 0.146 | 0.00% |

  取 **1500 m = 「最小且零截断」**。不用 1000 m 是因为被截断的 6.14% 恰好是最远的那批地块，
  它们的坐标会被压成同一个值 —— 这是**非线性**丢信息，比线性缩放更糟。
  改后实测：坐标 \|mean\| **0.045 → 0.290**（6.4×），per-column std **0.03 → 0.36**，
  两两坐标差中位数 0.0675 → **~0.45**，截断 **0.00%**。
- **一个必须说明的混淆**：本改动**同时**改变了 `z_G` 里 uav/depot 的位置尺度，而它是
  「UAV→地块」距离计算的另一半，所以若复测成功，**无法单独归因于节点坐标**。
  不过有一个反向论据：条目 32 的显式距离版本在 uav 位置尺度仍为 10000 时工作良好
  （+10.32，t=8.3），说明全局尺度不是「最近地块」决策的使能条件。
- **验证结果（100 轮 from scratch，`run_coords_scale1500/`）**：同配置、同评估方法。

  | ckpt | 坐标@10000 | 坐标@**1500** | 显式距离 `49249cc` |
  | --- | --- | --- | --- |
  | untrained | −42.99 / 25.1% | −41.65 / 24.2% | −43.38 / 28.2% |
  | ckpt_25 | −44.53（−0.64） | −45.46（**−3.72 ± 1.35，t=−2.8**） | −41.23（**+2.00**） |
  | ckpt_50 | −45.38（**−2.94**） | −44.50（**−2.96 ± 1.25，t=−2.4**） | −34.29（**+9.79，t=9.8**） |
  | ckpt_100 | −43.39（+0.93 ± 3.33，t=+0.3） | **−40.00（+3.05 ± 1.61，t=+1.9）** | **−33.35（+10.32，t=8.3）** |
  | 最近地块率 @100 | 24.0% | **28.1%** | **79.9%** |
  | 实走/最近 @100 | 1.89× | **1.74×** | **1.04×** |

  训练日志也一致：坐标@1500 的 `ratio_std` 从 0.097 涨到 0.183（坐标@10000 是
  0.064→0.110），`entropy` 降得更快（4.413→4.072 vs 4.444→4.301）—— **修正尺度确实改善了
  优化动力学**。
- **结论：尺度缺陷是真的（修它有可测收益），但它不是主因，也不足以让坐标路线追平显式距离。**
  1) 修尺度后配对收益从 **+0.93（不显著）升到 +3.05（t=1.9，仍不显著）**，最近地块率
     24.0% → 28.1%，实走/最近 1.89× → 1.74× —— 方向对、幅度小。
  2) 但同期显式距离是 **+10.32（t=8.3）/ 79.9% / 1.04×**，**领先约 7 个点、行为上差 2.9 倍**。
  3) 两条坐标路线在 **ckpt_25/50 都显著差于自己的未训练基线**（t=−2.8 / −2.4），
     说明存在一个**破坏性的早期阶段**；显式距离版本没有这个问题。
  4) 结构性差异仍在：显式距离**把「UAV→地块」的欧氏距离算好了**，「去最近」只是对一列输入
     取单调函数；坐标路线要求网络**自己学会算欧氏距离**，还要穿过 3 层 GAT（图上无 UAV 节点，
     UAV 坐标只在全局 `z_G` 里）。
- **保留的疑点（不够下终局结论）**：坐标@1500 在 50→100 轮之间从 −2.96 升到 +3.05，
  **仍在上升**，所以 100 轮可能不足以判定它「行不通」，只能判定它**在同等预算下远不如
  显式距离**。若要下终局结论需跑到 200–300 轮。
- **混淆说明的更新**：本改动同时改了节点中心与 `z_G` 的 uav/depot 位置尺度，故上面
  +0.93 → +3.05 的改善无法区分来自哪一处。
- **回滚方法**：`git revert <本提交 SHA>`（把两处尺度改回 10000 并删除 2 项新测试）。

### 34. 条目 33 消融实验的实测结果：静态节点坐标**未能学到空间决策**，与显式距离差距巨大 条目 33 消融实验的实测结果：静态节点坐标**未能学到空间决策**，与显式距离差距巨大
- **来源**：`git pull` 到 `5eaf410` 后，为条目 33 补做的验证（其 CHANGELOG 写了「运行结果记录在
  本次修改报告中」，但该提交里**没有报告文件**，只有 CHANGELOG，所以消融结论实际未被记录）。
- **方法**：同一套配置（`--num-updates 100 --seed 42`，地块 5~20 泛化，4 卡 DDP）从零训练，
  再用与条目 32 完全相同的双重指标评估：**20 个固定实例的逐实例配对 greedy 收益** +
  **「选中最近未完成地块」的比例**（随机基线 ≈ 1/未完成地块数）。
- **结果（两者都是各自架构的未训练基线之上配对计算）**：

  | ckpt | 静态坐标 `5eaf410` | 最近地块 | 实走/最近 | 显式距离 `49249cc` | 最近地块 | 实走/最近 |
  | --- | --- | --- | --- | --- | --- | --- |
  | untrained | −42.99 | 25.1% | — | −43.38 | 28.2% | — |
  | ckpt_25 | −44.53（−0.64 ± 3.00） | 21.9% | 2.05× | −41.23（**+2.00**） | 30.3% | 1.71× |
  | ckpt_50 | −45.38（**−2.94 ± 0.95，t=−3.1**） | 23.3% | 1.99× | −34.29（**+9.79，t=9.8**） | 68.5% | 1.08× |
  | ckpt_100 | −43.39（**+0.93 ± 3.33，t=+0.3**） | 24.0% | 1.89× | **−33.35（+10.32，t=8.3）** | **79.9%** | **1.04×** |

  训练日志自身的 sampled reward 也一致：静态坐标 100 轮 block 均值
  **−43.63 → −43.50（+0.13，完全平）**；显式距离 **−43.59 → −36.18（+7.41）**。
- **结论：条目 33 的消融是**负结果**。静态坐标版本在 100 轮内**
  1) 配对收益 **+0.93（t = +0.3）不显著**，ckpt_50 甚至**显著差于自己的未训练基线**（t = −3.1）；
  2) 「选中最近地块」比例 **24.0% ≈ 未训练 25.1%**，行为上**完全没有学到**该决策；
  3) 每步仍走最近距离的 **1.89 倍**（显式距离为 1.04 倍）。
  两者在 ckpt_100 相差 **约 10 个点**（−43.39 vs −33.35）。
- **一个可量化的缺陷（很可能是主因）**：坐标用 `rl.graph.position_scale_m = 10000` 归一化，
  但实测 60 个实例、790 个地块的真实坐标范围只有
  x ∈ [−1253, 1169] m、y ∈ [−1210, 1251] m（跨度约 **2400 m**）。于是归一化后
  |坐标| 均值仅 **0.045**、p95 仅 0.105，而同一 region 的其他 field 特征量级是
  **0.38~1.0**（area 0.377 / perimeter 0.436 / compactness 0.772 / remaining 1.0）
  —— **坐标通道比同级特征小约 11 倍**，而真正决定「谁最近」的地块两两坐标差中位数只有
  **0.0675**。没有任何值被截断（0.0%），所以不是正确性问题，而是**数值条件很差**。
  换成与工作区匹配的尺度（约 1000 m）会把坐标量级抬到 ~0.45，与其他特征可比。
- **另一层结构性原因**：显式距离把「UAV→地块」的欧氏距离**算好了**再交给 actor，
  「去最近」因此只是对某一列输入取单调递减函数；而静态坐标要求网络**自己学会计算欧氏距离**
  —— 并把信息从 3 层 GAT 传下来（图上没有 UAV 节点，UAV 坐标只在全局 `z_G` 里），
  这是一个难得多、也依赖消息传递保真的函数。
- **未做的事**：本条目只做验证与记录，**没有改代码**。是否回滚条目 33、或先修坐标尺度再复测，
  留给仓库维护者决定。
- **回滚方法**：本条目仅为文档，`git revert` 撤销即可（它不改变任何行为）。

---

## 2026-10-16

### 33. 用地块/边界静态坐标替代 Action 显式距离特征（消融实验）
- **文件**：修改 `coverage_env/rl/graph/feature_builder.py`、
  `coverage_env/rl/graph/graph_builder.py`、`coverage_env/rl/encoder/feature_embedding.py`、
  `coverage_env/rl/encoder/hetero_encoder.py`、`coverage_env/rl/decoder/action_decoder.py`、
  `coverage_env/tests/test_graph_builder.py`、`coverage_env/tests/test_policy_forward.py`；
  删除 `coverage_env/rl/decoder/action_spatial.py` 和
  `coverage_env/tests/test_action_spatial_features.py`。
- **变更（旧 → 新）**：Field 原始特征从 5 维扩为 7 维，追加归一化地块中心 `(x,y)`；
  Boundary 原始特征从 2 维扩为 4 维，追加归一化边界中心 `(x,y)`。坐标使用
  `rl.graph.position_scale_m`（默认 10,000 m）缩放并截断到 `[-1,1]`。Action Decoder 输入
  从 `384 + 5 + 128 = 517` 改为 `384 + 128 = 512`，不再拼接每动作 5 维显式距离。
- **原因**：验证策略能否从节点坐标和图消息传递中学习空间关系，减少人工构造的
  Action 距离特征；这是可回滚的输入表示消融，不代表已证明与显式距离性能等价。
- **兼容性**：旧 Field/Boundary 输入维度和带显式距离的 Decoder 权重均不兼容，需从头训练，
  不可直接加载此前 checkpoint。
- **验证**：更新图特征维度及 Policy 输入维度断言；运行结果记录在本次修改报告中。
- **回滚方法**：`git revert` 本条对应提交即可恢复 5/2 维节点特征及显式 Action 距离模块。

---

## 2026-10-15

### 32. 给每个候选动作加显式空间特征，让 actor 能表达「去最近的地块」
- **文件**：新增 `coverage_env/rl/decoder/action_spatial.py`、
  `coverage_env/tests/test_action_spatial_features.py`；修改
  `coverage_env/rl/decoder/action_decoder.py`、`coverage_env/tests/test_policy_forward.py`。
- **背景（条目 31 的根因）**：图的节点特征不含位置、边特征全是相对量（图平移不变），
  绝对位置只在 `z_G` 里被全局广播，对每个候选动作相同 —— 所以 actor 在结构上无法表达
  「去最近的地块」。实测策略选中最近地块的比例仅 18.2%（随机 ~11.7%），
  而一个平凡的最近地块启发式比它好 21%（−34.50 vs −43.76）。
- **变更（旧 → 新）**：`action_context` 由 `concat(action_vectors, z_G)` 改为
  `concat(action_vectors, x_action_spatial, z_G)`，decoder 输入由 512 变 **517**
  （384 + 5 + 128）。`x_action_spatial` 每行 5 维，全部归一化到 `[0, 1]`：
  `[UAV→地块质心, UAV→entry boundary, depot→地块质心, depot→entry boundary,
  entry→exit]`，尺度 `distance_scale_m = 2000`（与 site 摘要一致）。
  几何来源**优先取 transition 的 state**（与 `_global_sources` / `_site_source` 同理由，
  replay 时 environment 已经走到别处），缺失几何时退化为全零而不是抛异常。
- **影响**：decoder 首层输入维度变化，**旧 checkpoint 不兼容**，必须从头训练。
- **测试**：新增 4 项 —— 形状/取值范围/Environment 与 state 结果逐位一致；
  `UAV→entry` 这一列对候选的排序与真实几何排序完全相同（这是本改动的核心断言）；
  `action_context` 里确实嵌入了这块特征；几何缺失时退化为零。
  另把 `test_policy_forward` 里硬编码的 `4 * 128` 改为由模块维度推导（原写法会
  在维度变化时误报）。全量 121 项，仍只有 2 个改动前即存在的失败。
- **验证（已完成，`coverage_env/results/run_spatial_features/`，100 轮 from scratch）**：
  架构已变、旧 checkpoint 不兼容，故从零训练。注意**未训练基线本身也变了**
  （距离特征给了随机网络一个「偏好近处」的归纳偏置），所以参照系必须重测：
  新架构 untrained = −43.38 / 28.2%（旧架构是 −44.50 / 19.1%）。

  | checkpoint | greedy | sd | 配对 delta vs untrained | t | 选中最近地块 | 实走 vs 最近 |
  | --- | --- | --- | --- | --- | --- | --- |
  | untrained | −43.38 | — | — | — | 28.2% | — |
  | ckpt_25 | −41.23 | 6.40 | +2.00 ± 1.36 | 1.5 | 30.3% | 665 / 389 m（1.71×） |
  | ckpt_50 | −34.29 | 5.53 | +9.79 ± 1.00 | 9.8 | 68.5% | 425 / 394 m（1.08×） |
  | ckpt_75 | −34.53 | 5.00 | +9.13 ± 1.17 | 7.8 | 70.6% | 433 / 392 m（1.10×） |
  | ckpt_100 | −33.35 | 4.65 | +10.32 ± 1.25 | 8.3 | 79.9% | 403 / 386 m（1.04×） |
  | ckpt_150 | −33.58 | **4.24** | +10.01 ± 1.33 | 7.5 | **89.9%** | **402 / 400 m（1.005×）** |
  | ckpt_200 | −33.66 | 4.40 | +10.33 ± 1.32 | 7.8 | 70.8% | 412 / 383 m（1.08×） |
  | *最近地块启发式（参照）* | *−34.50* | *4.41* | | | | |

  **结论：根因诊断成立，修法有效且效果巨大。**
  1) 200 轮后 **配对改善 +10.33（t = 7.8）**，而旧架构跑满 200 轮只有 **+0.74（t = 0.43）**。
  2) **「选中最近地块」比例 28.2% → 70.8~89.9%**，每步实走距离从最近距离的 2.2 倍降到
     **1.005~1.08 倍** —— 行为层面确实学会了这个此前表达不出来的决策。
  3) **−33.66 优于启发式参照 −34.50**：学会「去最近地块」后还有超出。ckpt_150 的 89.9%
     降到 ckpt_200 的 70.8%，说明它会为能量/工作量等因素偏离纯最近，这是合理的。
  4) 连训练日志自身的 sampled reward 都一路上升（block 均值 −43.59 → **−35.26**，共 +8.33），
     而旧架构 200 轮该指标完全平；`mean_ep_fields` 全程 11.9~12.5，排除「抽到更简单地块」。
- **收益在 ~50–100 轮即饱和**：ckpt_100（−33.35 / +10.32）与 ckpt_200（−33.66 / +10.33）
  在噪声内完全相同，**100→200 轮零增益**，greedy 稳定在 ≈ −33.4。
  **所以剩下的空间不在这个杠杆上**，需换层面：工作量/entry-exit 选择、能量与补给、
  跨地块全局顺序（目前是贪心最近，未必全局最优）。
- **遗留问题（如实记录）**：后半程 critic 明显退化 —— 末 10 轮 `explained_variance`
  在 **−6.16 ~ +0.43** 乱跳，`value_mean` 在 −3 ~ −39 震荡，`adv_std` 有时与 `return_std`
  齐平（该轮基线失效）。可能原因：策略仍在快速变化（entropy 4.42 → 3.30）而 critic 追不上，
  或 critic 的 10× 学习率此时偏高。它**没有**影响本次策略结果（greedy 全程稳定），
  但很可能是 100 轮后停滞的原因之一，值得单独处理。

### 31. 根因定位：actor 的动作表示里**没有位置**，策略在结构上无法算「最近地块」
- **背景**：条目 26（修 critic，EV 0→0.92）、29（actor lr 10×）、30（λ=0）三个干预
  都没能让均值 reward 显著改善。于是先建立**参照系**，再查表示能力。
- **参照系（决定性）**：在 RL 动作空间里实现等价的「最近未完成地块」启发式
  （`/tmp/eval_nn.py`），用**同一个 reward 函数、同一批 20 个固定实例**：

  | policy | greedy 均值 | sd |
  | --- | --- | --- |
  | **最近地块启发式** | **−34.50** | 4.41 |
  | untrained 策略 | −44.50 | 7.46 |
  | 训练后 ckpt_200 | −43.76 | 4.62 |

  **任务远未饱和：一个平凡的启发式比训练后的策略好 9.26（21%）。**
- **策略连这个最基本的决策都没学会**（`/tmp/probe_choice.py`，10 个固定实例，
  greedy，统计「所选地块 == 质心最近的未完成地块」的比例）：

  | policy | 选中最近地块 | 随机基线 | 实走距离 vs 最近距离 |
  | --- | --- | --- | --- |
  | untrained | 19.1% | ~11.3% | — |
  | **trained-200** | **18.2%** | ~11.7% | **779.6 m vs 353.3 m** |

  训练前后**没有区别**（都在随机基线之上一点），且每步平均走的是最近距离的 **2.2 倍**。
- **根因（代码层确认）**：actor 的动作上下文是 `concat(action_vectors, z_G)`，其中
  `action_vectors` 由该动作的 field/boundary 嵌入拼成。而
  `coverage_env/rl/graph/feature_builder.py` 里：
  - `FieldFeatureBuilder` → `[area_norm, perimeter_norm, compactness, orientation, remaining_ratio]`
    —— **没有任何位置信息**；
  - `BoundaryFeatureBuilder` → `[length_norm, orientation]` —— **也没有位置**；
  - 位置只出现在 `build_uav_feature` 的 `x_u, y_u`（和 `GlobalFeatureBuilder`），
    而它们是**全局广播**进 `z_G` 的，对每个候选动作都相同。
  - 图上也没有 UAV 节点，所以不存在「UAV↔地块」的边来补偿。

  **结论：actor 完全拿不到「UAV 到候选地块」的距离，也就无法表达「去最近的地块」。
  这不是优化问题，是表示能力缺失。** 这也解释了为什么调 critic / lr / λ 全都无效
  —— 缺失的信息在 actor 的输入里，不在损失里。
- **λ 扫描结论（条目 30 的实验，两档都跑完）**：机制生效（`adv_std` 3.0→1.4、EV→0.97），
  但策略层面全部不显著，且点估计都为负、sd 随 λ 下降而变差：

  | λ | greedy 均值 | sd | 配对 delta vs ckpt_200 | t | 改善实例 |
  | --- | --- | --- | --- | --- | --- |
  | 0.95（基线 ckpt_200） | −43.76 | **4.62** | — | — | — |
  | 0.5（`run_gae_lam_0.5`） | −44.07 | 5.05 | −0.31 ± 1.25 | −0.25 | 12/20 |
  | 0.0（`run_gae_lam_0.0`） | −44.15 | 6.44 | −0.39 ± 1.47 | −0.27 | 11/20 |

  与根因诊断一致：优势估计变干净了，可 actor 依然没有位置信息可用。
- **至此优化侧的手段已穷尽**：critic（已修好，EV 0.92）、actor 学习率（10× 更差）、
  GAE λ（0.5 / 0 均无效）。三者都在改 loss 或优化，而缺失的信息在 actor 的**输入**里。
- **建议的下一步**：给**每个候选动作**加显式空间特征（UAV 当前位置到该动作 entry
  boundary / 地块质心的距离、到 depot 的距离、地块面积等），接进 `action_context`。
  这样「去最近地块」就变成输入的线性函数，应当立刻可学。

### 30. `--gae-lambda` 可命令行覆盖（优势估计的偏差/方差权衡）
- **文件**：修改 `coverage_env/rl/trainer/distributed.py`、
  `coverage_env/tests/test_training.py`。
- **变更（旧 → 新）**：`distributed.py` 新增 `--gae-lambda FLOAT`（缺省 `None` = 保留
  `default.yaml` 的 0.95），在 `_worker` 里覆盖 `config["ppo"]["gae_lambda"]`；
  原先 `--ppo-epochs` / `--batch-size` 的覆盖逻辑合并为 `ppo_overrides`。
- **原因**：条目 29 证明了「步长机制」对 actor 无效（actor lr 10× 实测更差），
  瓶颈是**policy-gradient 的信号质量**而非步长。`A(s,a)` 目前用 λ=0.95 的 GAE，
  几乎等于「该动作之后的全部回报」，其方差被 episode 结果噪声主导（实测同一实例内
  回报 sd ≈ 3.0，而动作质量能带来的差异只有 ~2）。λ→0 时 `A ≈ r + γV(s′) − V(s)`，
  是方差低得多的动作质量估计；**低 λ 引入的偏差只在 critic 不准时才有害，而当前
  EV = 0.92，正好满足使用它的前提** —— 这是修 critic 换来的、此前用不了的杠杆。
- **注意**：`epochs` 增大**不是**同类杠杆 —— 它只是在同一批 advantage 上多走几步，
  等价于增大步长，按条目 29 的结果预期无效；只有新的数据或更低方差的 advantage
  估计才治本。
- **测试**：新增 `AdvantageConfigTests`（`gae_lambda` 覆盖确实到达 agent；
  λ=0 时 advantage 的方差小于 λ=0.95）。
- **实验（进行中）**：从 `run_fields_5_20_final/ckpt_update_200.pt` 续训 50 轮，
  λ = 0.0 与 0.5 各一档，之后在 20 个固定实例上做逐实例配对评估。

### 29. actor 学习率独立可配（默认 10× = 3e-3）；更正「梯度裁剪限制步长」的误判
- **文件**：修改 `coverage_env/rl/ppo/ppo.py`、`coverage_env/config/default.yaml`、
  `coverage_env/tests/test_training.py`。
- **更正（重要）**：条目 28 里「`actor_grad_norm ≈ max_grad_norm`，说明 actor 步长受限」
  这个推断是**错的**。实测验证：`clip_grad_norm_` 只对梯度做**统一缩放**，而 Adam 对
  统一缩放**不变**（`m/√v` 不变），所以裁剪对 Adam 是 **no-op**，不构成任何步长限制。
  （实测：同一参数、同方向、梯度缩放 5 倍，8 步 Adam 后最大差 3e-8。）已把这条写进代码
  注释，避免以后再拿 `grad_norm` 当「受限」的证据。
- **变更（旧 → 新）**：`ppo` 新增 `actor_learning_rate`（缺省回落到 `learning_rate`），
  actor / critic 各自独立建 Adam；`default.yaml` 设 `actor_learning_rate: 0.003`（10×）。
- **保留下来的依据（比裁剪那条弱）**：Adam 每参数每步走 ≈ `lr`，故 `lr × steps` 限定一次
  训练中参数能走多远。共享 3e-4、200 轮 × 8 minibatch → actor 总位移仅约 0.48；
  critic 当初正是靠 10× 才够到 return 的量程。
  但 entropy 已经动过（4.40 → 3.76），说明 actor 并非完全走不动，所以这条依据不足以定论。
- **因此本次是实证而非推理**：用 `--resume ckpt_update_200.pt` 续训 50 轮（actor lr 10×），
  再在 **20 个固定实例上做逐实例配对评估**，与 ckpt_200 对比。
- **实测结果：候选 1 失败，方向为负。** 运行 `coverage_env/results/run_resume_actor_lr10x/`
  （201→250，exit 0，`ratio_std` 0.13→0.20、`entropy` 3.76→3.56 证明 actor 确实动得更快）：

  | policy | greedy 均值 | sd |
  | --- | --- | --- |
  | ckpt_200（actor lr 3e-4） | −43.76 | **4.62** |
  | ckpt_250（actor lr 3e-3） | −44.59 | **7.13** |

  **配对 delta = −0.83 ± 1.59，t = −0.52，8/20 改善，95% CI [−3.94, +2.29]**
  —— 不显著，点估计为负，且**一致性反而变差**（sd 4.62 → 7.13，把条目 28 里唯一的
  稳健收益部分抵消掉了）。
- **解释**：步长机制**不能从 critic 迁移到 actor**。critic 有明确的回归目标（return），
  步长大 → 更快逼近好的拟合；actor 的 policy-gradient 估计是**噪声主导**的，
  步长大 → 更快地在噪声上跑偏。这与条目 28 的观察一致：策略会变确定（entropy 下降）
  但均值不动。**瓶颈是信号而非步长。**
- **因此 `default.yaml` 把 `actor_learning_rate` 保持为基准 0.0003**（配置项保留，
  便于以后再试；`critic_learning_rate` 仍是实测有效的 0.003）。
- **测试**：`LearningRateTests` 断言 actor 保持基准、critic 保持 10×，以及两者可独立覆盖 /
  缺省回落基准。

### 28. 正式训练（200 轮，5~20 地块泛化）结果：critic 已修好，但均值仍无显著提升
- **运行**：`coverage_env/results/run_fields_5_20_final/`，`--num-updates 200 --seed 42`，
  未指定 `--num-fields`（=> `[5,20]` 每 episode 重采样），`critic_learning_rate=3e-3`。
  代码版本 `09b928d`。200/200 完成，exit 0，checkpoint 每 50 轮一份。
- **训练日志（`mean_ep_reward` = on-policy 采样回报）看起来完全平**：
  `OLS(reward ~ update)`：slope = **−0.00145 ± 0.00233，t = −0.62**；
  首/末三分之一 −43.47 vs −43.73（t≈−0.7）。20 轮 block 均值在 −43.2 ~ −43.9 之间震荡。
  同期内部指标却一路向好：`entropy` 4.40 → 3.76、`explained_variance` 0.67 → **0.92**、
  `critic_loss` 52 → **9.6**；`corr(reward, mean_ep_fields) = −0.020`（跨地块归一化仍有效）。
- **但把 checkpoint 拿出来在固定实例上做确定性（greedy）评估 —— 结论要打折，且必须以配对检验为准**：

  | checkpoint | greedy 均值 | sd | SE | **配对 delta vs untrained** | t | 改善实例数 |
  | --- | --- | --- | --- | --- | --- | --- |
  | untrained | −44.50 | 7.46 | 1.67 | — | — | — |
  | ckpt_50 | −44.59 | 5.84 | 1.31 | −0.09 ± 0.84 | −0.10 | 12/20 |
  | ckpt_100 | −44.54 | 6.18 | 1.38 | −0.04 ± 0.91 | −0.04 | 11/20 |
  | ckpt_150 | −43.76 | 4.16 | 0.93 | +0.74 ± 1.45 | 0.51 | 10/20 |
  | ckpt_200 | **−43.76** | **4.62** | 1.03 | **+0.74 ± 1.70** | **0.43** | 12/20 |

  **正确结论（在 20 个固定实例上做逐实例配对）**：
  1) **均值提升只有 +0.74，配对 t = 0.43，95% CI = [−2.60, +4.07] —— 不显著。**
     早先用 10 个实例得到 −44.44 → −42.11（+2.33）**是实例抽样造成的假象**
     （那 10 个里有一个 untrained 灾难样本 −73.76 → −44.24 的 +29.5 离群值）。
  2) **稳健成立的只有一个效应：方差显著下降**，sd 7.46 → **4.62**（约 −38%），
     SE 1.67 → 1.03；即策略变得更**一致**、不再出现灾难性 episode，但**平均水平没上去**。
  3) 因此「日志里 reward 不涨」**基本是真实的**，不是度量假象 —— 换成低方差的
     确定性评估后仍无显著改善。这一条更正了本节早先的判断。
- **修 critic 的价值仍然成立且必要**（EV 0 → 0.92、critic_loss 52 → 9.6、cross-field
  归一化 corr = −0.020 依然有效），但**它不是 reward 不涨的充分解释** ——
  修好 critic 只让策略变得更稳定，没有显著提升均值。
- **下一步的候选（尚未验证）**：`actor_grad_norm` 末段 ≈ 0.49 ≈ `max_grad_norm` 0.5，
  说明 actor 的梯度几乎每步都被裁剪，其步长同样受 `lr` 限制（与 critic 当初的问题同源）；
  `entropy_coef=0.01` 下 entropy 仍有 3.76（~100 候选均匀值 ≈ 4.6），探索成本约 1.2。
  可分别试「actor lr 提高」「rollout_steps / epochs 增大（更多在策略梯度步数）」
  「entropy_coef 降到 3e-3」。
- **建议的下一步**：给 trainer 加「固定实例上的定期确定性评估」并写入日志（把学习曲线
  的方差从 ~1.8 压到 <0.5），再用 `--resume` 续训对比。

### 27. DDP 训练支持从 checkpoint 续跑（`--resume`）
- **文件**：修改 `coverage_env/rl/trainer/distributed.py`、`coverage_env/rl/ppo/ppo.py`、
  `coverage_env/tests/test_training.py`。
- **变更（旧 → 新）**：
  1) `DistributedTrainer.train(num_updates, rollout_steps, *, start_update=1)` 新增
     `start_update`，循环从该 index 开始，`--num-updates` 仍表示**总目标轮数**。
  2) `_worker` 新增 `--resume PATH`：在 **DDP 包装之前**把 checkpoint 载入
     actor/critic/optimizer（这样 state_dict 键不带 `module.` 前缀），随后
     `start_update = load 返回的 update 索引 + 1`；各 rank 读同一个共享文件，
     载入后 `dist.barrier()` 再继续。
  3) `PPOAgent.load_checkpoint` 返回值由 `None` 改为 **checkpoint 的 update 索引**；
     并把 `_value_bias_initialized` 一并存取 —— 续跑时若不保留该标志，critic 的
     偏置热启动会重新触发，把已训练好的输出偏置覆盖掉。对旧格式 checkpoint
     该键缺省为 `True`（宁可不动，也不要覆盖）。
- **原因**：长训练一旦中断（本项目已在第 88 轮因地块摆放崩溃丢过一次 40 分钟）就只能从头再来；
  且「先跑 50 轮确认趋势再续跑」这种分阶段验证也需要它。
- **影响**：续跑**不是**与「一次跑完」逐位等价的轨迹 —— torch/环境 RNG 状态没有存进
  checkpoint，所以续跑后采样序列会分叉。对本用途（继续训练）无碍，但不要用它复现单次
  长跑的确切轨迹。
- **验证**：新增 2 项测试（载入返回 update 索引且保留热启动标志；
  `train(3, 4, start_update=4)` 不执行任何更新）；4 卡 DDP 端到端实测
  `--num-updates 1 --checkpoint-every 1` 存出 `ckpt_update_1.pt`，再
  `--resume ckpt_update_1.pt --num-updates 2` 打印 `next update 2` 且只跑了 update 2，
  actor checksum 由 870.000883 变为 869.665499（证明载入的权重确实被继续训练）。
- **回滚方法**：`git revert <本提交 SHA>`。

### 26. 定位并修复「critic 解释不了 return 方差」：critic 独立学习率（已验证 EV 0→0.88）
- **文件**：修改 `coverage_env/rl/ppo/ppo.py`、`coverage_env/config/default.yaml`、
  `coverage_env/tests/test_training.py`。
- **完整排查过程（含一次失败尝试，按时间顺序）**：
  1) `a684dde` **偏置热启动**：把 critic 输出偏置设为首个 return 批次的均值。
     `critic_loss` 立刻 342 → 68，`explained_variance` 一度升到 0.015，但随后衰减回 0；
     `value_std` 始终 ≤0.26 而 `return_std` 8~11 —— 说明只解决了「偏移」，没解决「尺度」。
  2) `a4b02fa` + `19bd340` **value 归一化（先运行尺度、后冻结尺度）**：**两版都不稳定**，
     都在 update 2 崩。`adv_std`/`return_std` 从 8.3 暴涨到 51.3，`critic_loss` 在
     0.4~138 之间振荡。根因：归一化把 critic 的输出乘上 `scale` 之后才喂回 GAE 的
     bootstrap，等于给 `returns → critic → bootstrap → returns` 这个环加了增益；
     原尺寸下该环是稳定的。
  3) `6975f12` **回退归一化**，恢复到「原始特征直给 critic + 偏置热启动」的稳定配置。
  4) `5d6f325` **critic 独立学习率（默认 10× = 3e-3）** —— 这一版成功。
- **根因（算术）**：return 偏移 ≈ −18、展布 ≈ 11，而 critic 最后一层权重初始化只有约
  ±0.06，要覆盖该范围需涨约 10 倍。Adam 对每个参数的步长 ≈ `lr`，8 minibatch/update
  → 约 2.4e-3/update → 需要 **200~400 轮**，而整个训练就是 200 轮。
  **所以 critic 是「步数预算不足」，不是「输入缺信息」。**
  这也解释了 `value_coef`（0.5）与 `max_grad_norm`（0.5）为何调不动它：Adam 按参数
  归一化，它们只改梯度**幅度**、不改**步长**；唯一能改步长的是 lr 或总步数。
- **改动**：`PPOAgent` 新增 `ppo.critic_learning_rate`（缺省回落到 `learning_rate`，
  向后兼容），actor / critic 分别建 Adam；`default.yaml` 设 `0.003`（10×）。
- **验证（15 轮，`--seed 42`，run 目录 `coverage_env/results/probe_critic_lr10x/`）**：

  | update | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 15 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | `explained_variance` | 0.036 | 0.082 | 0.253 | 0.565 | 0.734 | 0.862 | 0.694 | 0.856 | **0.908** | 0.891 |
  | `advantage_std` | 8.28 | 9.28 | 10.7 | 7.21 | 5.81 | 3.96 | 4.96 | 2.84 | 2.96 | 3.27 |
  | `return_std` | 8.27 | 9.82 | 11.2 | 10.4 | 10.6 | 10.5 | 11.3 | 10.6 | 10.6 | 11.2 |
  | `value_std` | 0.36 | 1.87 | 2.58 | 4.27 | 6.35 | 7.89 | 10.7 | 9.64 | 9.38 | 10.5 |

  前 3 轮 EV 均值 **0.124**，后 5 轮均值 **0.876**（max 0.908），且**全程稳定无爆炸**。
  关键旁证：`advantage_std` 从 ≈ `return_std` 降到约 **0.29 × return_std**
  —— 基线真正被减掉了；`value_std` 从 0.36 涨到 10.5，与 `return_std`（11.2）同量级。
  这已经接近探针测得的可预测性上限（0.88），即 critic 基本吃满了其输入中的信息。
- **尚未验证**：15 轮内 `mean_ep_reward` 仍在 −43 附近摆动（尚看不出趋势），
  `policy_loss` 仍 ≈ 0；需要完整 200 轮才能判断策略是否因此开始改进。
- **回滚方法**：`git revert 5d6f325`（或把 `default.yaml` 的 `critic_learning_rate`
  删掉即回落到共享 lr）。

### 25. 修法 1b：critic 改为直接消费「z_G + 原始 UAV/depot/布局特征」
- **文件**：修改 `coverage_env/rl/decoder/action_decoder.py`、`coverage_env/rl/ppo/ppo.py`、
  `coverage_env/rl/trainer/distributed.py`。
- **变更（旧 → 新）**：
  1) `CoveragePolicy._build_global_embedding` 改为返回 `(z_G, critic_input)`，其中
     `critic_input = concat(z_G, x_uav, x_depot, x_site)`；`forward` / `forward_batched`
     的输出新增 `"critic_input"`；`encode_graph` 返回值由 2 元组改为 3 元组
     `(embeddings, z_G, critic_input)`（`[1]` 语义不变）。
  2) `PPOAgent`：`ValueNetwork` 拆出 `input_dim`（原来把 `hidden_dim` 同时当输入与隐层宽度）；
     `PPOAgent.__init__` 按 `encoder.hidden_dim + uav_dim + depot_dim + site_dim` 推导出
     152 维 critic 输入；新增 `_critic_features(output)`（优先 `critic_input`，回退
     `global_embedding`）；`value_from_output` / `value_for_graph` / `_batched_minibatch_rows`
     统一走它。
  3) 诊断新增 `value_mean` / `value_std`（critic 预测的均值与标准差），用于区分
     「基线没学到」与「学到了均值但无状态依赖」。
  4) `DistributedTrainer` 的 next-value 编码同步改为 3 元组解包。
- **原因**：**修法 1（把布局特征接进 `GlobalStateEncoder`）不够**。重跑探针后，
  新 `z_G` 的线性可解码性只从 **0.140 升到 0.185**，而原始 13 维布局特征有 **0.458**。
  根因是架构性的：`GlobalStateEncoder` **只被 actor 的损失训练**，且在进入 critic 前被
  `.detach()` —— 布局信息若只经由它就等于穿过一个 critic 无法塑造的表征。
  另一个独立问题：48 轮里 `explained_variance ≈ 0`，**连线性探针在同样输入上都能拿到
  0.14~0.19**，说明 critic 自身也没拟合好。
- **验证**：critic 输入 152 维（128+10+2+12）、`encode_graph` 3 元组、`value_for_graph`
  正常；新增 24 项相关测试通过；全量 109 项仍只有 2 个改动前即存在的失败。
  效果（`explained_variance` 是否从 0 涨起来）在紧随其后的训练里验证。
- **回滚方法**：`git revert <本提交 SHA>`（恢复 `ValueNetwork(hidden_dim)` 与 2 元组
  `encode_graph`，并把 `value_from_output` 改回用 `global_embedding`）。

### 24. 修法 1：给 `z_G` 加入显式地块布局特征，修复 critic 无法预测 return
- **文件**：修改 `coverage_env/rl/decoder/global_state_encoder.py`、
  `coverage_env/rl/decoder/action_decoder.py`、
  `coverage_env/tests/test_global_context_and_role_embedding.py`。
- **变更（旧 → 新）**：
  1) `global_state_encoder.py` 新增 `build_site_feature(source)`（12 维）与
     `_site_tables()`：从 **Environment 或序列化 state dict** 计算
     `[num_fields, total_area, depot↔地块距离的 mean/max/min/std,
     地块两两距离的 mean/max/min/std, 地块面积 mean/std]`；新增 4 个归一化尺度
     （`max_fields_scale` / `max_total_area_scale` / `site_distance_scale_m` /
     `max_field_area_scale`）。
  2) `GlobalStateEncoder` 新增 `site_dim`（默认 12）与 `site_feature` 入参，
     `input_dim = graph_dim + uav_dim + depot_dim + site_dim`；`forward` 与
     `forward_batched` 都经由 `_assemble()` 按固定顺序拼接。
  3) `CoveragePolicy` 新增 `_site_source()`（**优先用 transition 的 state**，与
     `_global_sources` 同一理由），并在 `_build_global_embedding` 与 `forward_batched`
     里计算并传入 `x_site`。
- **原因**：`explained_variance` 48 轮恒为 0、`advantage_std ≈ return_std`，说明 critic
  没减掉任何基线。**探针实验**（50 instance × 3 局，嵌套交叉验证）定位了根因：
  可预测性上限 R²=0.864，但 `z_G` 只拿到 **0.140**，而 13 维显式空间特征拿到 **0.537**
  —— `MeanPool` 对地块的**数量、顺序、位置**全不变，而 return（单位面积路程成本）恰恰
  取决于 depot↔地块距离与地块散布。`num_fields` 单独仅 −0.054，说明归一化有效、缺的是几何。
- **注意**：`z_G` 同时馈入 critic 与 actor 的每个动作上下文，所以这一改动**同时**让 actor
  能看到布局摘要；网络首层输入由 268 维变为 280 维，**旧 checkpoint 不再兼容**。
- **验证**：新增 3 项测试 —— `build_site_feature` 12 维且 Environment 与 state dict 逐位一致、
  对地块顺序不变但对实例敏感、以及「整体平移地块必须改变 `z_G`」（因为池化对位置不变，
  变化只能来自 `x_site`）。全量 109 项，仍只有 2 个改动前即存在的失败。
- **回滚方法**：`git revert <本提交 SHA>`（并把 `GlobalStateEncoder` 的 `site_dim` 设回 0）。

### 23. PPO 训练诊断指标：定位「critic 收敛但 reward 不涨」
- **文件**：修改 `coverage_env/rl/ppo/ppo.py`、`coverage_env/rl/trainer/distributed.py`。
- **变更（旧 → 新）**：`PPOAgent.update()` 的返回字典新增
  `policy_loss`（advantage 加权 surrogate，与 entropy bonus 分离）、
  `advantage_std`（**归一化前**的原始 advantage 尺度）、`return_mean` / `return_std`、
  `explained_variance`（critic 对 return 方差的解释度 `1 - Var(target-pred)/Var(target)`）、
  `ratio_std`、`clip_fraction`、`approx_kl`、`actor_grad_norm`
  （`clip_grad_norm_` 在裁剪**前**返回的总范数）；`DistributedTrainer` 把这些写入 CSV，
  并在控制台第二行打印其中最关键几项。空 buffer 时返回全零，保证日志 schema 稳定。
  **只增加统计与记录，不改变任何训练数值**（advantage 归一化、loss、梯度裁剪均原样）。
- **原因**：88 轮正式训练显示 `mean_ep_reward` 从 −42.65 漂到 −43.90（块均值标准误 ≈0.26，
  即约 6 个标准误的**反向**漂移），与最初「`critic_loss` 收敛但 reward 不涨」同一症状；
  而 `entropy` 虽已算出却未记录，导致只能靠推理判断是「熵主导」还是「critic 太弱」。
- **首测（3 轮）已给出关键证据**：

  | update | entropy | policy_loss | explained_var | advantage_std | return_std | grad_norm |
  | --- | --- | --- | --- | --- | --- | --- |
  | 2 | 4.348 | −0.00088 | **+0.000** | 8.540 | 8.542 | 0.1343 |
  | 3 | 4.574 | −0.01005 | **+0.002** | 8.099 | 8.106 | 0.1692 |

  两点：① `explained_variance ≈ 0` 且 `advantage_std ≈ return_std` —— **critic 没有减掉任何
  基线**，advantage 几乎等于原始 return，信号被 return 的方差（sd ≈ 8.5）淹没；
  ② `policy_loss ≈ 0` 而 entropy bonus 约 `0.01 × 4.4 = 0.044`，且 `entropy` 在**上升**
  （4.35 → 4.57）—— 熵正则可能正在把策略推回均匀分布。
- **回滚方法**：`git revert <本提交 SHA>`。之后运行
  `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。

### 22. 修复跨 episode 泛化的地块摆放崩溃：`sample_components` 增加有限重试
- **文件**：修改 `coverage_env/env/instance_generator.py`、
  `coverage_env/tests/test_domain_randomization.py`。
- **变更（旧 → 新）**：`sample_components` 拆为「重试壳 + `_sample_components_once`」；
  前者最多尝试 `attempts`（默认 8）次，捕获摆放失败（`_sample_center` 抛出的
  `RuntimeError`）后整轮重抽，全部失败才抛出带尝试次数的 `RuntimeError`。
- **原因**：**这是条目 15 引入的回归。** 地块摆放是拒绝采样（`_sample_center` 只试 5000 个
  随机位置），密集 workspace 下即使「通常放得下」的地块数量也可能偶尔失败。旧代码整个训练
  只在启动时生成一次实例，所以几乎碰不到；改为**每 episode 重采样**后，一次正式训练要重采样
  数千次，稀有失败就变成了必然。实测一次 200 轮 4 卡训练在**第 88 轮**崩溃：
  ```
  RuntimeError: Unable to place non-overlapping fields in configured workspace
    environment.reset() → _resample_instance() → sample_components() → _sample_center()
  ```
  单独测量 5~20 地块各 120 次（共 1920 次）摆放失败率为 **0**，即 p 很小（约 1e-4 量级），
  与「3000 次重采样中出现 1 次」一致；按 p=1e-3 估计，重试 8 次后失败概率约 1e-24。
- **不影响采样分布**：重试只是多消耗 RNG，成功路径与原来逐位一致（未触发重试时，
  重抽序列完全相同——所以重启训练会复现前 88 轮的数据）。
- **验证**：新增 3 项测试 —— 前两次摆放失败仍能成功返回、尝试耗尽后抛出且信息含尝试次数、
  以及走完整 `reset()` 路径能恢复。全量 106 项，仍只有 2 个改动前即存在的失败。
- **回滚方法**：`git revert <本提交 SHA>`（把重试壳去掉，`_sample_components_once` 改回
  `sample_components`）。

### 21. DDP 训练日志增加「按 episode」指标，使跨地块数量泛化的趋势可评估
- **文件**：修改 `coverage_env/rl/trainer/distributed.py`。
- **变更（旧 → 新）**：`DistributedTrainer.train()` 的 rollout 循环新增逐 episode 累计
  `episode_reward`，在 `env_done` 时（此刻 `environment` 仍描述刚结束的那一集）记录该集
  reward 与地块数；rank 0 的 CSV 新增 `episodes` / `mean_ep_reward` / `mean_ep_fields`
  三列，控制台行追加 `eps=… mean_ep_reward=… mean_ep_fields=…`。
  **只增加记录，不改动任何训练逻辑**（梯度、rollout 长度、DDP 同步均不变）。
- **原因**：地块数量泛化后，128 步 rollout 会跨越 7~10 集、每集地块数不同，`reward` 只是
  rollout 求和，被实例方差主导（实测 −304 ~ −486）；而 `coverage_ratio` / `total_distance`
  是 rollout 结束瞬间的快照，经常为 0（如第 8 轮）。两者都无法支撑验收标准里的
  「reward 上升趋势」与「不同地块数量之间量级可比」两条。
- **效果（前 7 轮实测）**：`mean_ep_reward` 稳定在 **−41.0 ~ −44.3**，而同期
  `mean_ep_fields` 在 9.2 ~ 14.9 之间变化、`reward` 在 −304 ~ −452 之间摆动。
  即归一化后的「单位面积路程成本」与地块数量无关，验收标准第 1 条的量级可比性获得直接证据。
- **回滚方法**：`git revert <本提交 SHA>`。之后运行
  `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。

### 20. 可见性图连接器优化第二步：按 region 缓存多边形内部可见性子图
- **文件**：修改 `coverage_env/planner/coverage_path.py`、
  `coverage_env/planner/boundary_aware_sweep.py`、
  `coverage_env/tests/test_visibility_connector.py`。
- **变更（旧 → 新）**：
  1) `_shortest_path_inside_polygon` 新增 keyword-only 参数 `pair_cache`（默认 `None`，
     行为与原来完全一致）；对 `first >= 2` 的顶点对查表/写表，
     `start`/`end` 参与的顶点对永不缓存。
  2) `BoundaryAwareSweepPlanner.plan` 每次调用建一个 `visibility_pairs` 字典，透传给
     `_materialize_strokes` → `_connector`；字典生命周期与 `region_geometry` 一致，
     因此天然有界，不存在全局缓存增长或跨几何体下标串味的问题。
  3) `_connector` 由 `@staticmethod` 改为实例方法以携带该字典（仓库内无其他调用点）。
- **原因**：一次 `plan()` 只构造一个 `region_geometry`，却要为每个候选方向 / `reverse_lanes`
  反复调用 `_connector`；实测同一几何体平均被查 **12.7~19.4 次**。而
  `_shortest_path_inside_polygon` 的 O(V²) 谓词扫描里约 **88%** 是「多边形自身顶点两两之间」
  ——这部分只取决于几何体，与 `start`/`end` 无关，是纯重复计算。
- **不改变算法**：顶点集合、候选对的遍历顺序、边插入顺序（决定 Dijkstra 的并列择优）
  全部保持原样，只是跳过重复的 `covers` 谓词。
- **实测（固定权重与动作序列的 8 步 rollout，三次测量）**：
  改前 3.92s → 改后 **1.34~1.36s（2.90×）**；输出完全一致：
  `distance=10921.693648 coverage=0.397438`，
  trajectory `sha256=18599effde4501b3`（含/不含该步骤三次运行全部相同）。
- **回滚方法**：`git revert a689c83`；或删除 `pair_cache` 参数、`plan()` 里的
  `visibility_pairs`、`_materialize_strokes`/`_connector` 的透传参数，并把 `_connector`
  还原为 `@staticmethod`。之后运行
  `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。
- **测试**：`test_visibility_connector` 增至 6 项，新增「真实输入上 cached vs uncached
  逐点一致」与「只缓存多边形顶点对、不缓存 start/end」；planner/validation 相关 33 项通过。

### 19. 可见性图连接器优化第一步：prepared geometry 加速重复 covers 谓词
- **文件**：修改 `coverage_env/planner/coverage_path.py`；新增
  `coverage_env/tests/test_visibility_connector.py`。
- **变更（旧 → 新）**：`_shortest_path_inside_polygon` 里把 `polygon.buffer(1e-7)` 提出来
  只算一次，并用 `shapely.prepared.prep(...).covers()` 替换裸 `.covers()`：
  ```python
  visible = prep(polygon.buffer(1e-7))
  if visible.covers(direct): ...
  ```
- **原因**：该函数是 rollout 的 CPU 热点（约占 72%），成本来自约 **23 万次** shapely
  `covers` 谓词与约 **23 万次** `LineString` 构造。prepared geometry 会缓存内部空间索引，
  重复谓词快约 2 倍。（顺带发现：`polygon.buffer(1e-7)` 本身只要 0.025 ms，不是收益来源，
  原先算了两次也只是顺手合并。）
- **不改变算法**：顶点集合、O(V²) 候选对、遍历顺序、边插入顺序、Dijkstra 全部不变，
  只替换谓词实现。
- **实测（20 地块、`seed=42`，同一批 296 次 connector 调用逐输入 A/B）**：
  改前 8.38 ms/call → 改后 4.26 ms/call，**1.97×**，输出逐点完全一致；
  端到端 8 步 rollout：7.58s → 3.88s（约 **1.95×**，重复测稳定）。
- **回滚方法**：`git revert cef3fc2`（把 `prep(...)` 还原为 `polygon.buffer(1e-7).covers(...)`），
  删除 `test_visibility_connector.py`。之后运行
  `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。
- **测试**：新增 `test_visibility_connector.py` 4 项 —— 凹多边形黄金路径逐点断言（4 用例）、
  端点与包含性、prepared 谓词在合成几何与真实区域几何上与标量 `covers` 逐对一致（>500 对）。
  另跑 planner 相关 30 项测试全通过。

### 18. 修复 PPO replay 用错全局状态：`_global_sources` 改为优先 transition 的 state
- **文件**：修改 `coverage_env/rl/decoder/action_decoder.py`（`_global_sources`）、
  `docs/training_performance_notes.md`；新增
  `coverage_env/tests/test_ppo_replay_state.py`。
- **变更（旧 → 新）**：`CoveragePolicy._global_sources(environment, state)` 原先**先看
  environment**——只要 `environment.uavs` 非空就直接返回 `environment.uavs[0]` /
  `environment.depot`，`state` 只在没有 environment 时才用。现改为**先看 `state`**：
  从 `state["uavs"]` / `state["depot"]` 取 UAV 与 depot 特征，缺哪一项才回落到
  environment（`state=None` 或没有 `uavs` 时行为不变，例如 rollout 期的
  `value_for_graph`）。
- **原因**：`PPOAgent.update()` 调 actor 时不传 `environment`，`forward` 回落到
  trainer 绑定的活环境；而 replay 发生在整段 rollout **之后**，环境早已推进，于是重算出的
  `z_G`（进而 log-prob 与 value）与采集时记录的不一致。这直接破坏 on-policy 假设：
  首个 epoch 的 `ratio ≠ 1`，clipped surrogate 从一开始就在优化错误目标，critic 的
  回归目标也自相矛盾。属于条目 17 记录时顺带发现、当时未修的既有问题。
- **实测（10 条 transition，dropout=0，把活环境改到远离 rollout 终点后重算 log-prob）**：

  | | max abs Δlog-prob | ratio 范围 |
  | --- | --- | --- |
  | 修复前（env 优先） | 4.73e-03 | [0.9953, 1.0024] |
  | 修复后（state 优先） | **0.00e+00** | **[1.0000, 1.0000]** |

  即修复后 replay 与采集**逐位一致**，`ratio ≡ 1`。
- **为什么不影响 rollout**：rollout 时传入的 `state` 就是当前状态，`build_uav_feature` /
  `build_depot_feature` 对「UAV 对象」与「state dict」两条分支产生**完全相同**的向量
  （`get_state()` 已包含 `position/max_energy/max_payload/speed/coverage_width/
  remaining_energy/remaining_payload`）。新增测试
  `test_uav_and_depot_features_agree_between_object_and_state` 与
  `test_rollout_encoding_is_unchanged` 守住这一点。
- **影响**：会改变训练行为（这是修复本身的目的——首个 epoch 的 ratio 从 ≠1 变成 =1）。
  若需复现旧行为（不推荐），把 `_global_sources` 的优先级改回 environment 优先即可。
- **回滚方法**：`git revert <本提交 SHA>`（或恢复 `_global_sources` 的 environment 优先
  逻辑），删除 `test_ppo_replay_state.py`。之后运行
  `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。
- **测试**：新增 `test_ppo_replay_state.py` 6 项（对象/state 特征一致、`_global_sources`
  优先级与兜底、stale 环境不影响 replay、逐条与批量 replay 均复现 stored log-prob、
  rollout 编码不变）。

### 17. 图 batch 化接入 update()：action embedding 切片 + 批量策略前向（默认关闭）
- **文件**：修改 `coverage_env/rl/encoder/batched_encoder.py`、
  `coverage_env/rl/decoder/action_embedding.py`、
  `coverage_env/rl/decoder/global_state_encoder.py`、
  `coverage_env/rl/decoder/action_decoder.py`、`coverage_env/rl/ppo/ppo.py`、
  `docs/training_performance_notes.md`；新增
  `coverage_env/tests/test_batched_policy_update.py`。
- **变更（旧 → 新）**：
  1) `batched_encoder.py` 把批量前向抽成自由函数 `encode_graph_batch(encoder, batch)`，
     任意 `CoverageGraphEncoder` 实例可直接批量化（不再依赖子类或复制权重）。
  2) `ActionEmbedding.forward` 新增 `field_offset`/`boundary_offset`（默认 0）：把本图
     局部索引重定位到批 embedding 的行区间。
  3) `GlobalStateEncoder.forward_batched` 新增：原 `forward` 的 `reshape(-1)` 只服务单图，
     批量版保持 `[G, ...]` 前导维，输出 `[G, hidden]`。
  4) `CoveragePolicy.forward_batched(contexts)` 新增：**1 次 GNN** over 批图 + 逐
     transition 解码，返回与 `forward` 同构的输出（含 `action_distribution`/`mask`/
     `global_embedding`），两条路径可互换。
  5) `PPOAgent.update(buffer, *, batched=False)` 新增开关：批量路径用
     `_batched_minibatch_rows`（1 次编码 + critic 按 minibatch 一次求值），默认路径抽成
     `_per_transition_minibatch_rows`；**默认 `batched=False`，训练行为完全不变**。
  6) 新增 7 项测试：批量前向 vs 逐条前向（绑定环境 / 仅 state 两种）、分布合法性、
     空输入、update 两条路径损失一致、批量路径确实更新参数、空 buffer。
- **原因**：承接条目 16 的原型，用户要求「接着做 action embedding 切片，把只 batch encoder
  这条打通到可以真正接进 update()」。
- **实测结果**：
  - 策略前向等价（12 transition / 93~123 候选）：mask 完全相同，
    distribution 1.5e-08、log_prob 2.4e-07、entropy 9.5e-07、`global_embedding` 8.9e-07。
  - `update` 端到端（64 transition / epochs=4 / batch=64）：CPU 6.45s → 1.78s（3.62×），
    **CUDA 2.25s → 0.35s（6.39×）**；`actor_loss`/`critic_loss`/`entropy` 相对误差 < 1e-4。
  - 全量测试 90 项，仅剩 2 个改动前即存在的失败（见条目 15 的「已知失败」）。
- **注意事项**：
  1) 默认关闭；`DistributedTrainer`/`Trainer` 本次未接，避免静默改变训练语义。
  2) `dropout > 0` 时两条路径的 dropout mask 排布不同（统计等价、逐位不等价），故等价性
     测试用 `dropout=0`；默认 `dropout=0.1` 下属两种都合法的正则化实现。
  3) `places=5` 之类的**绝对**容差在这里不适用（`critic_loss` ~484，逐次前向差 ~1e-7 经多个
     optimizer step 放大到 ~1e-5），测试改用相对容差 1e-4。
- **顺带发现的既有问题**：`update()` 调 actor 时不传 `environment`，
  `CoveragePolicy.forward` 回落到 `self.environment`，于是 `_global_sources` 优先取
  **当前**环境的 UAV/depot 而非 transition 存下的 `state`——replay 首个 epoch 的 ratio
  因此 ≠ 1。**已由条目 18 修复**（本条提交时批量路径忠实复现了同一行为，故两者仍一致）。
- **回滚方法**：`git revert <本提交 SHA>`；或删除 `test_batched_policy_update.py`、
  `encode_graph_batch`、`ActionEmbedding` 的两个 offset 参数、`GlobalStateEncoder.forward_batched`、
  `CoveragePolicy.forward_batched`、`PPOAgent.update` 的 `batched` 参数与两个 helper
  （恢复内联的逐 transition 循环）。之后运行
  `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。

### 16. 图 batch 化原型：disjoint-union 编码器 + 等价性验证（不接入训练）
- **文件**：新增 `coverage_env/rl/encoder/batched_encoder.py`、
  `coverage_env/tests/test_batched_encoder_equivalence.py`；修改
  `docs/training_performance_notes.md`（P1 补充实测结论）。**未改任何训练路径代码。**
- **变更（旧 → 新）**：
  1) `batched_encoder.py` 新增 `collate_graphs()`（把 N 张单图拼成一张不连通大图：
     field 全部在前、boundary 全部在后，边端点重映射到批的统一索引空间，并记录
     `field/boundary/edge_batch` 与 per-graph offsets）、`segment_mean()`（按 graph 分段
     均值）、`batched_graph_context()`（替代全局 mean 池化）、`BatchedGraph` 容器与
     `BatchedCoverageGraphEncoder`（继承 `CoverageGraphEncoder`，共享权重，新增
     `forward_batched()`；原 `forward()` 保持不变）。
  2) 新增 8 项等价性与不变量测试：真实重采样实例逐位一致、跨字段边全空的退化场景、
     单图批、`global_feature` 按图堆叠、边不跨分量、boundary 局部索引不越界（回归守卫）、
     空批拒绝、CUDA 舍入级一致。
  3) `docs/training_performance_notes.md` 的 P1 增补实测小节。
- **原因**：用户要求先做一个「不接入训练、只验证大图拼接前后 encoder 输出逐位一致」的
  原型，用来决定 P1（图 batch 化）是否值得落地。
- **关键结论**：
  1) 由于 batch 采用类型分离布局，单图里的 `edge_index - n_field` **原样成立**（换成总
     field 数即可），`FieldBoundaryEncoder` 无需改动；真正要改的只有「全局 mean 池化 →
     按图分段 mean」一处，比条目 15 文档里估计的工作量小很多。
  2) CPU 上 `field_embedding`/`boundary_embedding`/三类 attention **逐位一致（diff=0.0）**；
     仅 pooled `graph_context` 差 ~2e-7~5e-7（`index_add_` 与 `mean` 累加顺序不同）。
     CUDA 上全部差异 ~1e-6（GEMM tiling）。
  3) 实测加速（64 图 / 4013 节点 / 纯 encoder forward）：CPU 1.22×，**CUDA 14.9×**
     （per-graph 98.1 ms → batched 6.6 ms），印证 GPU kernel launch 开销是主因。
- **踩坑记录**：初版把每条边的 boundary 索引减成「本图内 `[0, n_boundary_k)`」，导致不同
  图的 boundary 特征行**重叠**，输出误差约 1.0 却不抛异常；改为批级统一索引
  （`edge_index - n_field_total`）后归零。该不变量已由
  `test_boundary_indices_stay_inside_their_owning_graph` 守住。
- **未完成（接入训练前仍需做）**：action embedding 的 per-transition 切片、rollout 图快照
  的按 minibatch collate、`attention_debug` 多图语义、critic 侧 `z_G` 的 per-graph 消费。
- **回滚方法**：删除新增的 2 个文件；把 `docs/training_performance_notes.md` 的
  「P1 补充」小节删去即可。不影响任何既有训练/推理路径。
- **验证**：`python -m unittest coverage_env.tests.test_batched_encoder_equivalence` 8/8 通过；
  连同 `test_encoder`/`test_policy_forward`/`test_graph_builder` 共 16 项通过；
  直接运行 `python coverage_env/tests/test_batched_encoder_equivalence.py` 打印完整对比表。

### 15. 跨 episode 泛化 + 总路程 reward 重设计 + 训练效率调研
- **文件**：修改 `coverage_env/env/instance_generator.py`、`coverage_env/env/environment.py`、
  `coverage_env/rl/reward.py`、`coverage_env/config/default.yaml`、
  `coverage_env/rl/trainer/distributed.py`、`coverage_env/rl/trainer/trainer.py`、
  `coverage_env/rl/evaluation/evaluator.py`、
  `coverage_env/tests/test_boundary_guided_planner.py`、`coverage_env/tests/test_rl_interface.py`；
  新增 `coverage_env/tests/test_domain_randomization.py`、`docs/training_performance_notes.md`。
- **变更（旧 → 新）**：
  1) **跨 episode 泛化（任务 1）**：`InstanceGenerator` 拆出 `sample_num_fields()` /
     `sample_components()`（生成 `fields/depot/uavs/resolution`，不建环境、不离散化），
     `generate()` 增加 `randomize_each_reset`（显式 `num_fields` 时默认 `False`，
     省略时默认 `True`）。`CoverageEnvironment.__init__` 新增 `config`/`rng`/
     `randomize_each_reset`；`reset()` 在首次之后每轮调用 `_resample_instance()`，
     用环境持有的 `random.Random` 重新抽地块数量（`environment.num_fields` 的 `[min,max]`）、
     地块几何、depot 和 UAV 参数；新增 `_compute_total_area()` 并在每轮 reset 缓存
     `self.total_area`（离散化可覆盖面积之和）。`default.yaml` 新增 `uav.ranges`
     （`max_energy/max_payload/speed/coverage_width/alpha/beta` 的 min/max），
     `distributed.py` 不再固定 `num_fields=20`（`--num-fields` 默认改为 `None`，给了才固定），
     `Trainer`/`Evaluator` 的 `max_steps` 每轮按当前地块数重算。
  2) **reward 重设计（任务 2）**：`calculate_reward` 由
     `-λ1·d/ds - λ2·e/es + λ3·a/cs - λ4·frag/fs` 改为只保留
     `-distance / total_area * reward_scale`（step-level shaping，episode 累加即
     `-总路程/总面积`）；`environment.step()` 删除 fragmentation 前后计算与
     `_reward_scales()`/`_characteristic_distance()`/`_fragmentation_summary()`，
     改用当前 episode 的 `self.total_area`；`default.yaml` 删除 `rl.reward_weights`、
     `rl.reward_normalization`、`rl.fragmentation_small_component_max_points`，新增
     `rl.reward_scale: 100.0`。
  3) **训练效率调研（任务 3）**：新增 `docs/training_performance_notes.md`，只总结
     逐 transition 前向、DDP all-reduce、rollout planner 长尾的根因、优化方向、
     预期收益/工作量/风险，**未改任何性能代码**。
- **原因**：① 训练期间地块数量与 UAV 参数完全固定，策略过拟合单一场景；② 旧 reward
  由距离/能耗/覆盖/碎片化四项加权、信号混杂，且未对齐「最小化总路程」目标，跨地块数量
  不可比；③ update 的逐 transition 前向与高频 all-reduce 缺少书面调研。
- **取舍说明**：归一化用 `total_area`（离散化可覆盖面积）而非 `num_fields`，可同时消除
  面积差异；实测 5/10/20 地块的单次作业 `总路程/总面积 = 0.55/0.44/0.43`，跨地块数量可比
  （20 地块不再系统性更负）。`reward_scale` 取 **100**（而非示例的 1000）：实测比值约
  0.43~0.55，1000 会把 episode return 抬到 −430~−550、critic MSE ~2.5e5；100 使 episode
  return 落在 O(10~100)（−38~−55），critic MSE ~4e2，更易拟合。scale 与地块数量无关，
  不破坏归一化。task 3 未对 planner 的 CPU 长尾做实现。
- **回滚方法**：`git revert <本提交 SHA>`；或手动恢复 `InstanceGenerator.generate()`/
  `CoverageEnvironment`（删除 `config`/`rng`/`randomize_each_reset`/`_resample_instance`/
  `_replace_instance`/`_compute_total_area`/`total_area`）、`calculate_reward` 旧四项目标、
  `default.yaml` 的 `reward_weights`/`reward_normalization`/`fragmentation_small_component_max_points`
  与 `uav.ranges`、`distributed.py` 的 `num_fields` 固定逻辑、`Trainer`/`Evaluator` 的
  `max_steps`；删除 `test_domain_randomization.py` 与 `docs/`。之后运行
  `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。
- **验证**：单卡 `python -m unittest coverage_env.tests.test_training` 通过；新增
  `test_domain_randomization`（重采样/可复现/total_area/step reward）4 项通过；4 卡 DDP
  `--num-updates 2 --rollout-steps 8 --ppo-epochs 1 --batch-size 4` 跑通，4 rank
  actor 参数 checksum 一致（928.721299），无死锁、无 unused-parameter 报错；单卡泛化
  训练 6 episode 跑通（reward −38~−49，critic_loss ~4e2~7e2）。
- **已知失败（与本改动无关，改动前已存在）**：`test_uav.UAVSimulationTests.
  test_depot_and_manual_path_execution` 仍硬编码 `energy==40.0`（alpha 0.08 下应为 16.0，
  见条目 14）；`test_nearest_neighbor_episode` 5 地块基线因药量耗尽无法 10/10 完成
  （见条目 13 的「已知影响」）。两者在 `git stash` 回退到改动前代码后同样失败，故未在
  本次修复。

---

## 2026-10-14

### 14. 缩小 workspace + 调低 alpha，使 payload 成为主约束、电量宽裕
- **文件**：修改 `coverage_env/config/default.yaml`。
- **变更（旧 → 新）**：
  1) `environment.workspace`：`min_lat 31.20→31.218`、`max_lat 31.25→31.232`、
     `min_lon 121.42→121.462`、`max_lon 121.52→121.478`（workspace 由约 5.5×9.5 km 缩到
     约 1.5×1.5 km）。
  2) `field_generator.min_field_spacing`：`40.0 → 15.0`。
  3) `uav.energy.alpha`：`0.20 → 0.08`。
- **原因**：workspace 过大导致 20 个小地块散布（实测地块最近邻间距均值约 900 m、最大 3.8 km，
  depot 到地块均值约 3.3 km、最大 7.6 km），`alpha·distance` 的转移能耗把能量吃光，能量先于药量
  耗尽。缩小 workspace 后地块紧凑（间距均值约 280 m、depot 约 700 m），并调低 alpha 降低移动
  能耗，使 payload 成为主约束、电量宽裕。实测（20 地块、不补给 greedy、8 个 seed）：一次作业
  平均覆盖 4.2 个地块，药量先耗尽（剩余约 0.4%），能量还剩约 45.7%。
- **回滚方法**：恢复 `default.yaml` 的 workspace 四个值、`min_field_spacing: 40.0`、
  `alpha: 0.20`。之后运行 `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。

### 13. 地块几何缩小 + UAV 参数按真实农业无人机标定
- **文件**：修改 `coverage_env/config/default.yaml`。
- **变更（旧 → 新）**：
  1) `field_generator.field_size`：`min_area 4000.0 → 1000.0`、`max_area 8000.0 → 6000.0`（地块面积 1000~6000 m²，实测均值约 3813 m²）。
  2) `field_generator.shape`：`min_vertices 6 → 3`、`max_vertices 10 → 5`（顶点数 3~5）。
  3) `uav`：`max_energy 30000.0 → 1500.0`、`max_payload 500.0 → 50.0`、
     `payload_per_area 0.001 → 0.003`。
- **原因**：
  1) 地块顶点数/面积过大导致一次 `step_configuration` 几何规划耗时 5~11 秒（热点在
     sweep planner 的可见性图路径搜索，region_geometry 顶点随格点数膨胀）；缩小后实测降到
     约 0.72 秒，缓解测试/训练慢的问题。
  2) 原 `max_energy=30000`/`max_payload=500` 为「保证 5~20 地块不成为硬约束」的占位值；现按
     真实农业无人机（大疆 T60/T100、极飞 P150）标定：电池约 1500 Wh、药箱约 50 L、亩用量约
     2 L/亩（`payload_per_area=0.003`，即 0.003 药量/m²）。
- **回滚方法**：恢复 `default.yaml` 上述 6 个值（面积 4000/8000、顶点 6/10、
  max_energy 30000、max_payload 500、payload_per_area 0.001）。之后运行
  `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。
- **已知影响**：缩小参数后，默认 20 地块场景下单架次仅能覆盖约 3 个地块（能量先耗尽，见
  `alpha` 系数偏高的说明），依赖「能量/药量不成为约束」的旧集成测试（如
  `test_nearest_neighbor_episode.py` 期望 10/10 episode 覆盖完所有地块）将不再成立，需后续
  更新基线或启用自动补给。

### 12. 自动补给（auto resupply）：资源耗尽时自动返航补满
- **文件**：修改 `coverage_env/env/uav.py`、`coverage_env/env/environment.py`、
  `coverage_env/config/default.yaml`；新增 `coverage_env/tests/test_auto_resupply.py`。
- **变更（旧 → 新）**：
  1) `UAV` 新增 `replenish()`（能量/药量补满到上限，返回补入量），并新增累计字段
     `total_energy_recharged`/`total_payload_resupplied`（`__init__`/`reset` 维护）。
  2) `environment.py`：`step()` 中原 `done = self.is_done()` 改为——先判 `_all_fields_complete()`
     （完成则 `mission_complete` 并 `finalize_episode`）；否则看 `get_action_mask` 是否还有可行动作，
     无可行动作时调用 `_attempt_auto_resupply()`：若返航不可行或补满后仍无可行动作则正常终止（记录
     `termination_reason`），否则 UAV 返航 + 补满并继续（`done=False`）。新增
     `_has_feasible_action_at_full_resources()`（在 depot 满资源下探测是否有可行动作）与
     `_attempt_auto_resupply()`（返航 + 补满，info 带 `auto_resupply`/`resupply_count`/返航成本/补入量）。
     `get_summary()` 增加 `resupply_count`/`total_energy_recharged`/`total_payload_resupplied`。
  3) `default.yaml`：新增 `rl.allow_auto_resupply: true`。
- **原因**：此前 UAV 能量/药量耗尽导致所有动作不可行时 episode 直接终止，即使任务还没完成；现在
  在确认「满资源下仍存在可行动作」的前提下自动返航补满，让单次任务可覆盖更大范围（测试用 payload
  受限场景验证跨地块补给）。
- **回滚方法**：删除 `test_auto_resupply.py`；`uav.py` 移除 `replenish()` 与两个累计字段；`environment.py`
  将 `step()` 的 done 判定恢复为 `done = self.is_done()`，删除 `_has_feasible_action_at_full_resources`/
  `_attempt_auto_resupply`/`_resupply_count`/`_termination_reason` 及 `get_summary()` 三个新字段；
  `default.yaml` 删除 `allow_auto_resupply`。之后运行
  `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。

### 11. PPO 快速可行性筛选与失败 transition
- **文件**：修改 `coverage_env/env/environment.py`、`coverage_env/config/default.yaml`、
  `coverage_env/tests/validation/test_constraint_feasibility.py`、
  `coverage_env/tests/test_boundary_guided_planner.py`；新增
  `coverage_env/tests/test_failed_action_transition.py`。
- **变更（旧 → 新）**：动作 mask 的 workload 估算不再对每个候选 action 调用完整覆盖路径预检；
  改用 entry 距离、估计扫描距离、返航距离、覆盖面积能耗和可用药量的快速保守估算，并缓存
  boundary growth selection 与当前未覆盖状态下的可达面积。新增 `rl.fast_estimate_safety_factor`
  （默认 1.25）用于抬高快速估算成本。选中动作在执行层仍使用实际 planner 和资源量精确校验。
  `step()` 对预检或执行阶段的预期规划/资源错误返回负奖励失败 transition，不抛异常；若执行过程中
  已产生部分 UAV/覆盖更新，会先回滚位置、电量、药量、覆盖状态、轨迹和执行记录。失败 transition
  的状态不变、距离/能耗/药耗/覆盖增益为零，并写入 episode log。连续失败达到
  `rl.failure_termination_threshold`（默认 5）时结束当前 episode，让 Trainer 正常开始后续 episode。
- **原因**：避免训练时对数百个候选动作重复运行几何 planner，并保证单个边缘资源失败不会中断 PPO
  rollout 或留下部分执行状态。
- **回滚方法**：恢复 `environment.py` 的 `_preview_action_feasible()` 实现/调用及原有抛错流程；删除新增失败
  transition 测试，并恢复两个已修改测试中的异常断言；移除 `default.yaml` 中三个 `rl` 新配置项。之后运行
  `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。

## 2026-10-13

### 10. Environment 真实药量消耗 + 转移/作业路径分离
- **文件**：新增 `coverage_env/tests/test_payload_and_transfer_separation.py`；修改
  `coverage_env/env/uav.py`、`coverage_env/planner/configuration_executor.py`、
  `coverage_env/env/environment.py`、`coverage_env/config/default.yaml`。
- **变更（旧 → 新）**：
  1) `UAV.execute_path` 返回新增 `payload_consumption`/`remaining_payload`；新增
     `total_payload_consumed` 累计药耗（`__init__`/`reset`/`execute_path` 维护）。
  2) `ConfigurationExecutor.execute` 由单个 `execute_path(total_path, area)` 拆为三次显式调用：
     `entry_transit(area=0)` → `coverage(area=covered_area)` → `exit_transit(area=0)`；
     `CoverageExecutionResult` 新增 `payload`/`transfer_distance`/`coverage_distance`。
  3) `environment.py`：execution record/feedback 记录 `payload`/`transfer_distance`/`coverage_distance`；
     `get_summary` 增加 `total_payload`/`remaining_payload`；`estimate_workload` 缓存 key 加
     `remaining_payload`；`_estimate_workload_uncached` 用 `remaining_payload / payload_per_area`
     封顶可达面积；`_refine_workload_for_execution` 额外校验药量。
  4) `default.yaml`：`payload_per_area: 0.0 → 0.001`，`max_payload: 100.0 → 500.0`（占位，保证当前
     5~20 地块场景药量不成为硬约束；约束逻辑已就绪，后续按真实药量/系数再调）。
- **原因**：此前药量未真实消耗；转移与作业路径在能耗/药量上未显式分离；workload 估算未考虑药量。
  现在转移只耗电 `alpha*distance`（不耗药），作业耗电 `alpha*distance + beta*area` 且耗药
  `gamma*area`（`gamma = payload_per_area`）；药量作为硬约束参与可行性（不足则 action 不可行）。
- **回滚方法**：删除新增测试文件；`uav.py` 移除 `payload_consumption`/`remaining_payload` 返回字段与
  `total_payload_consumed`；`configuration_executor.py` 恢复单次 `execute_path(total_path, area)` 并删除
  result 的三个新字段；`environment.py` 移除 payload/transfer/coverage 记录、`get_summary` 药量字段、
  `estimate_workload` 药量封顶与缓存 key、`_refine` 药量校验；`default.yaml` 恢复
  `payload_per_area: 0.0`、`max_payload: 100.0`。之后运行
  `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。

### 9. Phase 11 设计修正：Global State + Entry/Exit Role Embedding
- **文件**：新增 `coverage_env/rl/decoder/global_state_encoder.py`、
  `coverage_env/tests/test_global_context_and_role_embedding.py`；修改
  `coverage_env/rl/decoder/action_embedding.py`、`action_decoder.py`、`decoder/__init__.py`、
  `coverage_env/rl/ppo/ppo.py`、`coverage_env/rl/trainer/trainer.py`、
  `coverage_env/env/uav.py`、`coverage_env/env/instance_generator.py`、`coverage_env/config/default.yaml`。
- **变更（旧 → 新）**：
  1) Action embedding 由 `[z_F, z_B(e_in), z_B(e_out)]` + 5 维 `GlobalEncoder(global_feature)` 改为
     `[z_F, z_B(e_in)+r_entry, z_B(e_out)+r_exit, z_G]`（仍为 4×128=512 维）。新增可学习角色向量
     `r_entry`/`r_exit`，显式区分 boundary 入口/出口语义；entry/exit 仍共享同一张 boundary embedding 表。
  2) 新增 `GlobalStateEncoder`：`z_G = MLP(concat(g_graph, x_UAV, x_Depot))`，其中
     `g_graph = concat(MeanPool(Z_F), MeanPool(Z_B))`；`x_UAV` 为 10 维
     `[E_max,Q_max,speed,coverage_width,x,y,E_remaining,Q_remaining,energy_ratio,payload_ratio]`；
     `x_Depot` 为 2 维 depot 坐标。删除旧 `GlobalEncoder`。
  3) Critic（`ppo.py` 的 `ValueNetwork`）由「pool field/boundary + 5 维 global」改为直接消费 `z_G`；
     `value_for_graph` 增加 `environment` 参数，trainer 相应传参。
  4) UAV 新增 `max_payload`/`remaining_payload`/`payload_per_area`（默认 0 不消耗），在 reset/get_state/
     execute_path 维护；instance_generator 与 config 接线。
- **原因**：旧 action embedding 缺少全局状态（无 UAV 能力/药量、无图池化），且 entry/exit 无角色语义，
  策略无法适应不同能力 UAV 或区分入口/出口。
- **回滚方法**：删除新增的 2 个文件；`action_embedding.py` 恢复无 role 向量的 3 段拼接并恢复 `GlobalEncoder`；
  `action_decoder.py` 恢复 `GlobalEncoder(embeddings["global_feature"])` 构建 global_embedding；
  `ppo.py` 的 `ValueNetwork` 恢复 3 输入（field/boundary/global pooling）；`trainer.py` 恢复
  `value_for_graph(next_graph)` 单参调用；`uav.py` 删除 payload 三字段及相关逻辑；`instance_generator.py`/
  `default.yaml` 删除 payload 接线。之后运行 `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证。

### 8. 项目初始化为 Git 仓库并推送到 GitHub
- **文件**：`.gitignore`（新增 `.claude/`、`coverage_env/results/` 两行）；项目根目录初始化 `.git/`。
- **变更（旧 → 新）**：项目由「非 git 仓库、靠 CHANGELOG 记录回滚」改为「git 仓库，本地 `main`
  分支已 commit（`initial commit`）并推送到 `https://github.com/lqy7333-del/graph-uav-cpp.git`」。
  `.gitignore` 额外排除本地工具状态（`.claude/`）与可再生成产物（`coverage_env/results/` 约 190MB
  日志/图片）；`__pycache__`、`.pytest_cache` 等此前已排除。
- **原因**：用户要求用 GitHub 做代码版本回退（不额外编写说明文档）。
- **回滚方法**：删除 `.git/` 目录即回到纯文件 + CHANGELOG 记录状态；`.gitignore` 新增的两行直接删去即可。

### 7. Boundary-aware Coverage Executor 重构
- **文件**：新增 `coverage_env/planner/growth_edge.py`、`boundary_region_generator.py`、
  `boundary_aware_sweep.py`、`coverage_env/tests/test_boundary_guided_planner.py`；修改
  `coverage_env/planner/configuration_executor.py`、`coverage_env/planner/__init__.py`、
  `coverage_env/env/environment.py`、`coverage_env/baseline/nearest_neighbor.py`、
  `coverage_env/rl/reward.py`、`coverage_env/config/default.yaml`、
  `coverage_env/visualization/plot.py`、`coverage_env/visualization/episode_visualizer.py`、
  `coverage_env/main.py`、`coverage_env/tests/test_configuration_executor.py`、
  `coverage_env/tests/test_entry_anchor_difference.py`。
- **变更（旧 → 新）**：旧 executor 直接依据 Field/剩余点生成 coverage region 和 sweep path；新流程根据
  entry/exit boundary 选择增长边，从边界种子逐点连通扩张覆盖区，再用有限方向候选和两状态 DP
  联合选择扫描线方向、顺序及入口/出口边上的端点。workload 区域超出增长边可达面积时拒绝执行。
  修正种子点整体排序会造成 workload 前缀断连的问题；窄区域的扫描线放在区域中部，并为超出半个
  swath 的覆盖点补充扫描线。执行结果及可视化增加增长边、剩余覆盖点等诊断信息。baseline 的
  workload 上限改为采用 Environment 的增长边可达估计；reward 增加碎片化惩罚 `lambda4`。
  Coverage action、GNN、Policy 和 PPO 接口保持原样。
- **原因**：避免覆盖区按 workload 截断后不连通、扫描线无法命中窄区域，以及路径候选评估为每个
  方向都重复构建昂贵的可视线连接。DP 先用直线代价下界筛选候选，仅对有希望的候选生成实际连接。
- **回滚方法**：删除本节新增的 4 个文件；将本节列出的已修改文件恢复为 2026-10-12 版本。
  其中 reward/config 的回滚还需移除 `lambda4`、fragmentation normalization 和小碎片配置；环境与
  baseline 恢复旧的 workload/fragmentation 逻辑；executor 恢复旧 `RegionGenerator`/`CoveragePath`
  调用。之后运行 `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证回滚结果。
  该重构随项目文件一并进入 `a166a95` 初始提交，因此 Git 中没有此重构之前的 executor 版本，
  不能单独回退到重构前代码；如需恢复该旧版本，需要从外部备份或旧版文件取回。后续修改应单独提交，
  可使用 `git revert <commit SHA>` 生成可审查、可推送的回滚提交。之后运行
  `python -m unittest discover -s coverage_env/tests -p "test_*.py"` 验证回滚结果。

---

## 2026-10-12

### 6. 基线（NearestNeighbor）加入真实返航
- **文件**：`coverage_env/env/environment.py`、`coverage_env/tests/test_nearest_neighbor_episode.py`
- **变更**：新增 `CoverageEnvironment.finalize_episode()`（任务完成后调用 `return_to_depot()`）；
  `step()` 改为复用 `finalize_episode()`；基线 episode 循环末尾调用 `environment.finalize_episode()`，
  使 baseline 的 summary 也计入返航距离/能耗。
- **原因**：用户要求基线同样走真实返航，而非只预留能量。
- **回滚**：删除 `test_nearest_neighbor_episode.py` 中的 `environment.finalize_episode()` 一行即可
  （`step()` 的返航逻辑保留）。

### 5. 测试夹具 / 演示统一从 config 读取能量系数
- **文件**：`coverage_env/config/__init__.py`（新增 `energy_parameters()`）、`coverage_env/main.py`、
  `coverage_env/tests/test_uav.py`、`test_configuration_executor.py`、`test_entry_anchor_difference.py`、
  `test_mission.py`、`test_rl_interface.py`、`tests/validation/support.py`
- **变更**：把各处硬编码 `energy_consumption_parameters={"alpha": 0.2, "beta": 0.01}` 改为
  `energy_consumption_parameters=energy_parameters()`（从 `default.yaml` 读取）；`test_uav.py` 中
  硬编码的 `assertAlmostEqual(energy, 12.0)` 改为 `uav.alpha * 10 + uav.beta * 1000`（自洽）。
- **原因**：beta 后续还会改，单点来源避免再次漂移。
- **回滚**：把各文件 `energy_parameters()` 改回字面量 `{"alpha": 0.2, "beta": 0.01}`，
  删除 `config/__init__.py` 的 `energy_parameters` 函数及其 `__all__` 导出。

### 4. reward 归一化
- **文件**：`coverage_env/rl/reward.py`、`coverage_env/env/environment.py`、`config/default.yaml`
- **变更**：`calculate_reward` 新增 `distance_scale / energy_scale / coverage_scale` 参数，三项各除以特征尺度；
  λ 默认 0.001/0.01/0.1 → 1.0/1.0/1.0；新增 `rl.reward_normalization` 配置段；`_reward_scales()` 从环境
  派生尺度（总可覆盖面积 / max_energy / 特征距离），可被 `rl.reward_normalization` 覆盖。
- **原因**：旧实现 coverage 项主导（单步 reward ~522，critic MSE 数十万量级）。
- **回滚**：`reward.py` 恢复 `-λ1*d - λ2*e + λ3*a`（λ 默认 0.001/0.01/0.1）；删除 `environment.py`
  的 `_reward_scales` 调用与 `default.yaml` 的 `reward_normalization` 段。

### 3. 真实返航（RL step 接口）
- **文件**：`coverage_env/env/environment.py`、`config/default.yaml`
- **变更**：新增 `CoverageEnvironment.return_to_depot()`（真正飞回并计费、更新轨迹）；`step()` 在
  done 且全部地块完成时自动返航，返航代价计入 terminal reward 与 `info["return_to_depot"]`；
  `get_summary()` 增加 `returned_to_depot` 字段；新增 `rl.return_to_depot: true` 开关。
- **原因**：此前只在 feasibility 估算里"预留"返航能量，不真正飞回 Depot。
- **回滚**：删除 `return_to_depot()`/`finalize_episode()` 方法与 `step()` 中的返航分支，
  删除 `default.yaml` 的 `return_to_depot` 键。

### 2. max_energy 提升
- **文件**：`config/default.yaml`
- **变更**：`uav.max_energy: 20000.0 → 30000.0`。
- **原因**：beta 改为 0.02 后面积能耗翻倍，20 地块基线在 20000 Wh 下出现单种子能量不足；
  提高电池容量使环境自洽（占位值，后续按正式情况再调）。
- **回滚**：`max_energy` 改回 `20000.0`。

### 1. beta 默认值统一为 0.02
- **文件**：`config/default.yaml`、`coverage_env/main.py`、`coverage_env/rl/action_mask.py`
- **变更**：`beta: 0.01 → 0.02`（YAML / main.py / action_mask 回退默认三处对齐）。
- **原因**：spec/README/UAV 类默认均为 0.02 Wh/m²，唯独 YAML 是 0.01，不一致。
- **回滚**：上述三处 `0.02` 改回 `0.01`。


## 105. 2026-10-30 — 返航机动计费统一与训练门槛修正

- 基于 `5490b97` 修复其提交说明与实际实现不一致：返航路径仍只有终点、补给分支在方向清除后重算成本。
- `return_to_depot()` 在执行前保存真实 `[start, depot]` 航段及有效方向，统一计算并返回每架 UAV 和汇总的基础/机动时间；到达后清除方向。step 消费返回费用，不再独立重算。
- 保留非零补给服务时间先入反馈再计算 reward 的语义。
- 新增独立返航参考值、非零服务时间、连续两局 reset/账本/reward 闭合回归；重复动作测试按环境真实新增面积无条件核对去重，不再仅在新增面积为零时检查。
- checkpoint 协议改为完成数量优先；仅全部完成的候选比较固定完整验证集时间，不再使用 ≥95% 后排除失败实例的平均值。
- 本机不启动训练。工作站须在新版本上做真实 DDP 短链路及 exact-resume 验证，再按冻结协议启动 A/B。
- 回滚基线：`5490b97`（含已知返航遗漏，不用于正式时间目标训练）。

- 验证：机动时间、自动补给、episode 配对、转弯账本、DDP runtime 共 39 项：38 通过、1 项本机 Gloo 多进程测试按环境开关跳过；真实 GPU DDP 留给工作站。
