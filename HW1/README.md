# HW1 · Word Analogy

以詞向量的加減運算回答類比題。先評估預訓練向量，再比較自訓模型在不同語料、抽樣比例和訓練設定下的表現。

- [課程規範](Assignment1/NLP_HW1_word_emb.pdf) · [原始範例](Assignment1/main.ipynb) · [語料下載說明](Assignment1/README.md)
- [正式 Notebook 與英文報告](NLP_HW1_NCU_114502540.ipynb) · [中文閱讀版](docs/NLP_HW1_NCU_114502540_中文版.ipynb)
- [繳交 ZIP](NLP_HW1_NCU_114502540.zip) 內含正式 Notebook 與 [requirements.txt](requirements.txt)。

## 實驗圖表

| 問題 | 圖表 |
| --- | --- |
| 訓練語料量如何影響正確率？ | [Wikipedia 抽樣比例](figures/q2_accuracy_vs_ratio.png) |
| 各種語料在哪些類別表現較好？ | [語料比較](figures/q3_corpus_comparison.png) |
| 改變模型設定會如何影響結果？ | [其他實驗](figures/q5_variants.png) |

在 HW1 目錄執行正式 Notebook。[執行用題庫](data/questions-words.csv)與課程提供的 CSV 相同。大型語料和本機訓練權重需另行準備。
