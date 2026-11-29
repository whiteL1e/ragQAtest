# 评测说明

## 数据集

`eval/dataset.jsonl` 共 50 条，分布：

| 类型 | 数量 |
| --- | --- |
| factoid | 20 |
| comparison | 10 |
| exact | 10 |
| unanswerable | 5 |
| multi_turn | 5 |

字段：

```json
{
  "id": "fact-001",
  "question": "……",
  "query_type": "factoid",
  "history": [],
  "gold_evidence": [{"source_file": "chapter3.md", "snippet": "……"}],
  "reference_answer": "……",
  "notes": "chapter3"
}
```

`gold_evidence` 用 `{source_file, snippet}` 而不是 Chunk ID，避免重新切分后金标失效。评测运行时会读取 SQLite 中的 Chunk 文本，把 snippet 映射到实际 Chunk。

## 指标

- **Recall@5**：重排后 top-5 中存在任一金标 Chunk 记为 1，否则 0；对 45 条可回答题取平均。
- **MRR**：重排后 top-20 中第一个金标 Chunk 的排名 `r`，取 `1/r`；无命中记 0；对 45 条可回答题取平均。
- **引用准确率**：
  - 引用级 precision：每个 `[n]` 对应片段是否能支持其所在句子，取平均。
  - 答案级全对率：一条答案的全部引用都被判定支持才算正确。
  - LLM judge 不可用时回退为 jieba 词重叠率 ≥ 0.5。
- **拒答准确率**：5 条不可回答题中正确拒答的比例。

目标：Recall@5 ≥ 0.80、MRR ≥ 0.60、引用准确率 ≥ 0.85、拒答准确率 ≥ 0.80。

## 运行

```powershell
python eval/run_eval.py --limit 5 --no-judge
python eval/run_eval.py --mode extractive
```

报告输出到 `eval/reports/report-<UTC时间戳>.json` 与同名 `.md`。退出码：达到目标为 0，未达到为 1，数据集格式错误为 2。

## 失败样例

报告中的 `failures` 列出 Recall@5 未命中的问题，可用于排查：

1. 金标 snippet 是否完整落在单个 Chunk 内；
2. Query 改写是否丢失主题；
3. 路由权重是否低估 exact/sparse 通道；
4. 重排阈值是否过高导致误拒答。
