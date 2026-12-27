# TAICA-NTHU-NLP

115-1 自然語言處理（TC5004） / 國立清華大學高宏宇教授（Hung-Yu Kao） / NCU 114502540

[課程教材](Materials/) / [助教作業影片](Materials/Assignments/) / [期末考題 PDF](Exam/NLP_Exam_2026_final.pdf) / [IKMLab 課程原站](https://github.com/IKMLab/NTHU_Natural_Language_Processing/tree/main/2026)

## 四次作業

| 主題 | 課程原檔 | 自行實作與分析 | 正式交件 |
| --- | --- | --- | --- |
| [HW1 詞向量類比](HW1/) | [規範、範例與題庫](HW1/Assignment1/) | [Notebook](HW1/NLP_HW1_NCU_114502540.ipynb) / [圖表](HW1/figures/) | [ZIP](HW1/NLP_HW1_NCU_114502540.zip) |
| [HW2 算術序列生成](HW2/) | [規範、範例與資料](HW2/Assignment2/) | [Notebook](HW2/NLP_HW2_NCU_114502540.ipynb) / [實驗](HW2/experiments/) / [權重](HW2/checkpoint.pt) | [ZIP](HW2/NLP_HW2_NCU_114502540.zip) |
| [HW3 繁體中文事實查核](HW3/) | [規範與範例](HW3/Assignment3/) | [Notebook 與報告](HW3/NLP_HW3_NCU_114502540.ipynb) | [ZIP](HW3/NLP_HW3_NCU_114502540.zip) |
| [HW4 程式生成](HW4/) | [規範與範例](HW4/Assignment4/) | [版本紀錄](HW4/VERSIONS.md) / [研究筆記](HW4/RESEARCH.md) / [實驗](HW4/experiments/) | [V24 Notebook](HW4/NLP_HW4_NCU_114502540.ipynb) / [ZIP 與 CSV 雜湊](HW4/PRIVATE_SHA256SUMS) |

HW4 最終採用 V24。Kaggle 公開榜 **0.9500**、私人榜 **0.9175**，最終排名 **66 / 592**。交給 NTU COOL 的 ZIP 含競賽題目快取，依 [Kaggle 資料規則](https://www.kaggle.com/competitions/nthu-nlp-2026-assignment-4-code-generation/rules)僅保留在本機。[重現說明](HW4/README.md)列出重新生成和使用快取重播的方法。

## 驗證封存內容

從根目錄使用 Python 3 執行。驗證程式只讀取檔案，比對 [SHA-256 清單](SHA256SUMS)、ZIP 項目和獨立檔案，不會載入模型或執行 Notebook。

```sh
python3 scripts/verify_archive.py
```

持有 HW4 原始 ZIP 和 CSV 時，使用 `python3 scripts/verify_archive.py --private` 一併驗證這兩個檔案。HW2 的訓練環境與測試指令另見 [HW2 說明](HW2/README.md)。
