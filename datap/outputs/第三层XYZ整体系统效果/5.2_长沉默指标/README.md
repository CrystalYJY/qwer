# 5.2 长沉默指标

## 指标定义

- 长沉默次数：持续时间≥15秒的沉默事件数；
- 长沉默累计时间：所有长沉默事件完整时长之和；
- 最长沉默时间：单次长沉默事件的最大时长；
- 已记录长沉默时间占比：已记录长沉默累计时间 ÷ 最长记录时长。

## 结果

| 指标 | 条件X中位数 | 条件Y中位数 | 条件Z中位数 | Friedman χ² | p | Kendall's W |
|---|---:|---:|---:|---:|---:|---:|
| 长沉默次数（次） | 3 | 3 | 2 | 13.000 | 0.002 | 0.310 |
| 长沉默累计时间（秒） | 111.779 | 84.42 | 64 | 27.714 | <0.001 | 0.660 |
| 最长沉默时间（秒） | 43.648 | 38.994 | 31.91 | 18.000 | <0.001 | 0.429 |
| 已记录长沉默时间占比 | 49.09% | 26.36% | 15.41% | 42.000 | <0.001 | 1.000 |

Friedman 检验用于三条件总体比较。两两比较使用配对 Wilcoxon 检验及 Holm 校正。

## 已记录长沉默时间占比

计算明细、Friedman 检验和图均使用同一列比例。三条件 Friedman 检验为 χ²(2) = 42.000，p = 7.58 × 10⁻¹⁰，Kendall’s W = 1.000。

X–Y、X–Z 和 Y–Z 的 Holm 校正后 p 值均为 2.86 × 10⁻⁶。逐事件表中的 `event_observation_window_s` 记录沉默事件的提取窗口。

[63 次条件记录的计算明细](known_silence_coverage_sensitivity.csv) · [Friedman 检验](known_silence_coverage_friedman.csv)

## 论文图

[已记录长沉默时间占比](已记录长沉默时间占比.svg) 采用箱线图叠加参与者散点。

## 文件说明

- `long_silence_events.csv`：从日志提取的逐个长沉默事件及起止时刻；
- `long_silence_xyz.csv`：21人×3条件的长沉默指标；
- `long_silence_summary.csv`：三条件描述统计；
- `long_silence_friedman.csv` 和 `long_silence_pairwise_wilcoxon.csv`：总体检验及配对检验，`long_silence_ratio` 以最长记录时长为分母；
- `已记录长沉默时间占比.svg/png`：三条件箱线图；
- `long_silence_5_2.xlsx`：整合工作簿。

结果表和图片已经固化在本目录中；对应生成脚本已移除。
