# HW3 · Fact Verification

以 CFEVER 繁體中文資料做三階段事實查核。對於支持與反駁的判斷，前五句證據必須涵蓋至少一組完整標註，才能計入 FEVER Score。

[作業說明](Assignment3/README.md) · [規範](Assignment3/NLP_HW3_Fact_Verification.pdf) · [原始範例](Assignment3/sample_code.ipynb) · [實作與報告](NLP_HW3_NCU_114502540.ipynb) · [繳交 ZIP](NLP_HW3_NCU_114502540.zip)

1. 在完整 Wikipedia 標題中找出候選頁面，保留前五頁。
2. 用字元 bigram 篩選候選句，再以 MacBERT cross-encoder 重排證據。
3. 用 RoBERTa-wwm-ext-large 做三分類，並在驗證集校正證據不足的判斷門檻。

報告記錄的公開榜分數為 **0.85600**。在 Kaggle 掛載[官方資料](https://www.kaggle.com/competitions/nthu-nlp-2026-assignment-3-fact-verification/data)，啟用 GPU 和模型下載後，依序執行 Notebook。ZIP 內含同一份 Notebook。
