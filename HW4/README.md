# HW4 · Code Generation

[NTU COOL](https://cool.ntu.edu.tw/courses/62124/assignments/413784) · [規範](Assignment4/NLP_HW4_Code_Generation.pdf) · [範例](Assignment4/sample_code.ipynb) · [正式 Notebook](NLP_HW4_NCU_114502540.ipynb) · [版本與分數](VERSIONS.md) · [研究筆記](RESEARCH.md)

## V24 正式交件

Kaggle 提交 60530669 的公開榜為 **0.9500**，私人榜為 **0.9175**，最終排名 **66 / 592**。選入最終評分的是 V24 和 V15。NTU COOL 於 2026 年 12 月 27 日 12:43 收到 `NLP_HW4_NCU_114502540.zip`。本目錄的 Notebook 和 ZIP 內的檔案逐位元相同，報告和 AI 協作聲明都在其中。

每題讓三個凍結模型產生多份 Python 程式，透過 WASI 在題目指定的輸入上執行。以每支程式的完整輸出向量分組，保留整組結果。兩輪皆有分歧時，綜合執行票、斷言似然與裁判票，對第二池一致的選項加分，再以兩種反向題意評分微調次序。V24 比 V15 改動 8 題，公開榜增加 0.0050，私榜增加 0.0075。

## 從公開版重新生成

1. 在空白的 Kaggle 工作目錄開啟正式 Notebook，掛載[官方資料](https://www.kaggle.com/competitions/nthu-nlp-2026-assignment-4-code-generation/data)。本機使用時，將 `train.jsonl`、`dev.jsonl`、`test.jsonl` 和 `sample_submission.csv` 放入 `data/`。
2. 設定 `REPLAY = False`，使用兩張 T4 或相容環境，依序執行。Notebook 會安裝 vLLM 0.35.0 並建立工作模組。保留每一階段的 `runs/` 以便跨工作階段續跑。重新抽樣可能改變分數。
3. 最終 `submission.csv` 涵蓋 600 題、1,890 次函式呼叫。歷史開發腳本依賴當時的中間檔，從頭執行請使用正式 Notebook。

## 用本機交件包重播

依[助教的快取說明](https://cool.ntu.edu.tw/courses/62124/discussion_topics/560642)，ZIP 隨附 32 份 JSON。部分檔案包含原題與輸入，依[競賽資料規則](https://www.kaggle.com/competitions/nthu-nlp-2026-assignment-4-code-generation/rules)保留在本機。可從根目錄用 `python3 scripts/verify_archive.py --private` 比對[原始檔案雜湊](PRIVATE_SHA256SUMS)。

解壓到空目錄，讓 `runs/` 與 Notebook 並列，保留 `REPLAY = True` 即可用 CPU 重播。也可在 HW4 目錄放好上述資料、原始 ZIP 和 `submission.csv`，以 Python 3.12 執行下列指令。這會在暫存目錄執行交件 Notebook 並比對 CSV，請只用已核對的原始 ZIP。

```sh
python3 experiments/final/check_zip.py
```

本機驗證結果為 `BYTE MATCH 369219016ac8070fa54502f5bd9f31190519bd34e07b1ed5894a918dfacaac62`。

## 開發期封裝流程

以下指令依序組合 V10、V15 和 V24，需另備當時的 `runs/resume/` 中間結果，包括 `orig10`、`replay10`、`replay12`、`v15.csv` 與 `result24`。最後一步預設寫入 `trial24/`，加上 `--deliver` 時寫入 `deliver24/`。

```sh
python3 experiments/final/build.py
python3 experiments/v15/build15.py
python3 experiments/v24/build24.py
```
