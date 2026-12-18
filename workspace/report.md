# 随机数据分析报告

## 数据来源
- 文件：`data.csv`
- 样本量：100 个随机整数
- 取值范围：1 ~ 1000（`random.seed(42)`，结果可复现）

## 统计结果

| 指标 | 数值 |
| --- | --- |
| 均值 (Mean) | 452.8 |
| 中位数 (Median) | 410.0 |
| 最大值 (Max) | 997 |

## 简要分析
- 均值 452.8 高于中位数 410.0，说明数据分布略微右偏（存在少量较大的值拉高均值）。
- 最大值 997 接近取值上限 1000，属于正常范围内的极端值。
- 整体数据分布较为均匀，符合 1~1000 均匀随机抽样的预期（理论均值约 500.5）。

## 复现方式
```python
import random, csv, statistics

random.seed(42)
data = [random.randint(1, 1000) for _ in range(100)]

with open('data.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['index', 'value'])
    for i, v in enumerate(data, 1):
        w.writerow([i, v])

print(statistics.mean(data), statistics.median(data), max(data))
```
