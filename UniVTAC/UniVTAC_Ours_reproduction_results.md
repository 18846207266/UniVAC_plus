# UniVTAC「Ours」行复现结果对照

**数据截止**：2026-11-15 21:24 CST（服务器时间）
**队列状态**：✅ 全部完成。`eval_7tasks/summary.txt` 同时含主队列 `ALL_READY_TASKS_DONE`（11:45:44 收尾）与诊断队列 `ALL_DIAG_DONE`（18:31:51 收尾）；8 个任务均 `exit=0`、各跑满 100 episode，服务器无残留评测进程。
**评测环境**：218.8.245.125 / GPU1 单卡 / `:90.1` + `CUDA_VISIBLE_DEVICES=1`（GL 与 CUDA 同卡）/ 去 `--headless` / fail-fast 代理 / `taskset -c 0-11` 限核
**口径**：每任务 100 episode，seed `1000000–1000099`，官方 `policy_last.ckpt` + `dataset_stats.pkl`，按各任务官方 `log.log` 指定的 `TRAIN_CONFIG`，`task_config=clean`
**官方标尺**：各 checkpoint 自带 `log.log`（同为 100 episode、同 seed 范围）；论文表格 Ours 行（29/71/46/31/24/28/56/99，平均 48.0）仅作参考，公平对比以 `log.log` 为准。

---

## 一、公平可比的 6 个任务

这 6 个任务权重与归一化 stats 齐全、配置与官方同口径，**可与官方数字直接对比**。

| 任务 | 复现成功率 | 官方 ckpt `log.log` | 论文表格 Ours | 复现 − 官方 |
|---|---:|---:|---:|---:|
| Lift Can (`lift_can`) | **34 / 100** | 29 / 100 | 29 | +5 |
| Pull-out Key (`pull_out_key`) | **45 / 100** | 48 / 100 | 46 | −3 |
| Put Bottle in Shelf (`put_bottle_in_shelf`) | **8 / 100** | 28 / 100 | 31 | **−20** |
| Insert HDMI (`insert_HDMI`) | **15 / 100** | 14 / 100 | 28 | +1 |
| Insert Tube (`insert_tube`) | **63 / 100** | 64 / 100 | 56 | −1 |
| Grasp Classify (`grasp_classify`) | **100 / 100** | 100 / 100 | 99 | 0 |
| **平均（6 个）** | **44.2%** | **47.2%** | **48.2%** | **−3.0** |

**排除唯一异常项 `put_bottle_in_shelf` 后的 5 个**：复现 **51.4%** vs 官方 **51.0%**（差 +0.4 个百分点）——几乎完全吻合。

> 注 1：论文表格数字与 checkpoint 自带 `log.log` 数字并不逐一相同（如 Insert HDMI 论文 28 / 官方 log 14），推测来自不同评测轮次或 checkpoint setting。**公平对比以官方 ckpt `log.log` 为主标尺**，论文表格仅列作参考。表中「论文表格 Ours」列的 48.2% 是这 6 个任务对应论文值之平均；全 8 任务论文平均为 48.0。
>
> 注 2：`lift_can` 34% 来自 2026-11-14 用户单独评测（`eval_result/ACT/lift_can/deploy/2026-11-14_15:51:30/log.log`），不在本次 `eval_7tasks` 队列内；其余 5 个可比任务均由本次队列产出，日志已逐条复核。

---

## 二、不可公平比较的 2 个任务（官方数据缺陷）

| 任务 | 复现结果 | 官方 `log.log` | 论文表格 | 判定 |
|---|---:|---:|---:|---|
| Lift Bottle (`lift_bottle`) | **0 / 100**（`stats=None` 下界诊断，15:07 完成） | 46 / 100 | 71 | ❌ 不计入平均 |
| Insert Hole (`insert_hole`) | **0 / 100**（`stats=None` 下界诊断，18:31 完成） | 39 / 100 | 24 | ❌ 不计入平均 |

**原因**：这两个任务的官方权重包在 modelscope 仓库里**漏发了 `dataset_stats.pkl`**（目录只有 `log.log` / `metadata.json` / `policy_last.ckpt`）。缺了它，ACT 的 `pre_process` 用原始关节角、`post_process` 不做动作反归一化，动作尺度全错 → 必然 0%。各任务 stats 数值差异极大（`action_std` 从 0.01 到 0.79），**不能借用其他任务的**。日志已确认 `stats 加载次数 = 0`、有 stats 缺失告警。

这两个 0% **不代表策略能力**，只是下界诊断值，不能与官方 46% / 39% 对标，也**不计入任何平均值**。

---

## 三、公平性依据（为什么这次对比成立）

- **同 seed、同 episode 数**：所有任务 `1000000–1000099`，各跑满 100 个 episode（`Final Result` 均为 `N/100`），8 个任务 `exit=0`，无提前终止或异常跳过。
- **同权重、同配置**：官方 `univtac/policy_last.ckpt` 均 `All keys matched successfully`；`dataset_stats.pkl` 均正常加载（可比 6 个各 1 次）；按官方 `log.log` 逐任务指定 `train_config` / `train_config_all`。
- **渲染环境对齐**：零 `GLInterop` / `windowing` / `GLFW` / `createSwapchain` 报错；simulation start 80 s、Task init 97.66 s（官方 71.89 s）。
- **物理步长一致**：各任务 episode 平均时长 22.4 s（`grasp_classify`）～161.9 s（`insert_HDMI`），与任务复杂度匹配，无异常快退。
- **场景映射一致**：`put_bottle_in_shelf` 复现成功的 8 个 seed 中有 6 个也在官方成功列表内，证明随机场景与官方对齐。

---

## 四、唯一未解释偏差：Put Bottle in Shelf（8% vs 官方 28%）

已排除的原因：

- 不是配置错误：`stats` 加载、`All keys matched`、`train_config` 均正确，零 GL 报错、无 `Traceback`。
- 不是 seed 不一致：范围与官方完全相同，成功 seed 高度重叠。
- 不是该任务独有的渲染故障：所有任务日志都各有 5 条相同的 `Failed to create MDL shade node ... gelsight_mini_case_*/Looks/Plate/Shader`（凝胶板 MDL 材质连 AWS S3 被墙），非本任务特有，且其他任务成功率仍贴合官方。
- 不是日志报错吞掉 episode：100 个 seed 结果完整，8 个 success 明确。

更可能的解释：该任务需要把瓶子精确放进架子，对接触/摩擦等物理细节最敏感，仿真环境的细微差异（Isaac/UIPC 小版本、材质解析）把一批「边界 seed」从成功推到失败。**这一项应如实标为未解释偏差，不隐藏、不修饰**。若要进一步确认，可在同一配置下重跑一轮或逐 seed 对比失败原因。

---

## 五、日志与进程完整性核查（2026-11-15 21:24 只读复核）

- **队列标记**：`eval_7tasks/summary.txt` 同时含 `ALL_READY_TASKS_DONE` 与 `ALL_DIAG_DONE`；主队列 5 个 `DONE` + 诊断队列 2 个 `DIAG DONE` 行全部 `exit=0`。
- **episode 完整性**：8 个任务 `Final Result` 均为 `N/100(…)`；`insert_hole_nostats.log` 末尾明确记录 `[100] Seed 1000099 failed after 128.09 s`（最后一个 seed），证明 100 个 episode 跑满、无提前终止。
- **无异常退出**：所有任务 `exit=0`，日志无 `Traceback`；`pgrep` 未发现残留的 `eval_policy` / 队列脚本进程（唯一命中的是本次只读检查命令自身）。
- **日志中的非致命告警（如实列出）**：
  - `insert_hole` 日志尾部有 Kit 退出阶段的 `carb` 警告（`omni.hydratexture.plugin was already released`）与 `app_menu` 菜单 delegate 警告，属 Isaac Sim 关闭期常见告警，不影响成功率。
  - 8 个任务日志各有相同的 5 条 `Failed to create MDL shade node ... gelsight_mini_case_*/Looks/Plate/Shader`（凝胶板 MDL 材质连 AWS S3 被墙），为共有现象，非单任务故障（详见第四节）。
- **连接说明**：本次复核时服务器 sshd 因未认证连接堆积返回 `Exceeded MaxStartups`，经低频重试后连上；期间**未启动/终止任何评测进程、未修改任何服务器文件**，全程只读。

---

## 六、结论

- 环境对齐后，**8 个任务中 6 个权重齐全的任务全部跑出非零成功率**，其中 5 个与官方同口径平均仅差 **+0.4 个百分点**；`lift_can` 34%（官方 29%）、`insert_tube` 63%（官方 64%）、`grasp_classify` 100%（官方 100%）、`insert_HDMI` 15%（官方 14%）、`pull_out_key` 45%（官方 48%）均高度贴合。
- **复现方法有效**，此前所有 0% 均由渲染环境未对齐造成。
- 剩余 2 个任务的 0% 属官方权重包缺 `dataset_stats.pkl`，非复现失败；如需补齐，只能向作者索取该文件或从训练数据重算。
- **队列已全部结束**：主队列 `ALL_READY_TASKS_DONE` + 诊断队列 `ALL_DIAG_DONE`（`insert_hole` 2026-11-15 18:31:36 跑完 0/100），8 个任务均 100 episode、`exit=0`，无残留进程。
- **唯一未解释偏差**仍为 `put_bottle_in_shelf` 8% vs 官方 28%（−20），如实保留、不计入「排除异常项」的均值以外做任何修饰。

---

## 附：日志位置

- 汇总：`/home/wjy/UniVTAC/eval_7tasks/summary.txt`
- 各任务日志：`/home/wjy/UniVTAC/eval_7tasks/<task>.log`、缺 stats 两任务为 `<task>_nostats.log`
- `lift_can`（用户 11-14 单独跑）：`/home/wjy/UniVTAC/eval_result/ACT/lift_can/deploy/2026-11-14_15:51:30/log.log`
- `insert_hole` 诊断完成时间：`2026-11-15 18:31:36`（`Final Result: 0/100(0.00%)`）
- 查进度：`cd /home/wjy/UniVTAC && cat eval_7tasks/summary.txt`
