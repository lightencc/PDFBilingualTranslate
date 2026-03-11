# PDFParaTranslate

将英文 PDF 转换为中英双语版本，支持两种输出：

- `PDF -> 双语 PDF`：在每段英文下方插入中文翻译，并尽量保持原 PDF 版式。
- `PDF -> 双语 EPUB`：提取段落后输出 EPUB，每段英文后跟中文翻译。

## 环境准备

```bash
cd /Users/ellachan/Documents/Developer/Projects/PDFParaTranslate
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# 编辑 .env，填入 GEMINI_API_KEY
# 默认后端：genai + gemini-3-flash-preview
```

## 用法

### 1) 生成双语 PDF

```bash
source .venv/bin/activate
python bilingual_converter.py pdf \
  "/path/to/input.pdf" \
  "/path/to/output.bilingual.pdf"
```

建议将输出统一放到单独目录，例如：

```bash
mkdir -p ~/Downloads/PDFParaTranslate_outputs
```

可选参数（部分）：

- `--font-size 10`
- `--min-font-size 8.5`
- `--max-para-ratio 3.0`
- `--translator-backend gemini`（默认，使用 `google-genai`）
- `--gemini-model gemini-3-flash-preview`
- `--translator-backend google`（兜底）
- `--translator-backend llm`（OpenAI 兼容兜底）
- `--llm-model gpt-4.1-mini`
- `--gap-before 4`
- `--gap-after 6`
- `--group-y-tolerance 14`（同一“行带”合并阈值，减少英文切裂）
- `--font-file "/System/Library/Fonts/Hiragino Sans GB.ttc"`
- `--cache .cache/translation_cache_enzh.json`
- `--glossary-file /Users/ellachan/Documents/Developer/Projects/PDFParaTranslate/glossary.default.json`（术语表，JSON）
- `--max-pages 5`（仅处理前 N 页用于测试）
- `--quality-report /path/to/layout_report.json`
- `--dry-run`（不调用在线翻译，仅做流程验证）

### 2) 生成双语 EPUB

```bash
source .venv/bin/activate
python bilingual_converter.py epub \
  "/path/to/input.pdf" \
  "/path/to/output.bilingual.epub" \
  --title "Your Book Title"
```

### 3) 自动精修排版（推荐）

```bash
source .venv/bin/activate
python bilingual_converter.py refine \
  "/path/to/input.pdf" \
  "/path/to/output.bilingual.refined.pdf" \
  --quality-report "/path/to/refine_summary.json"
```

### 4) 核查与逐页截图

```bash
source .venv/bin/activate
python bilingual_converter.py audit \
  "/path/to/output.bilingual.refined.pdf" \
  --screenshot-dir "/path/to/page_screenshots" \
  --layout-report "/path/to/tight_spacing.report.json" \
  --audit-report "/path/to/layout_audit.json"
```

## 实现说明

### 双语 PDF（版式保留策略）

采用“页面切片 + 位移拼接”策略：

1. 提取每页英文文本块（按视觉顺序）
2. 逐段翻译为中文
3. 在段落底部插入翻译所需高度
4. 将原页面按横向切片拷贝到新页并整体下移下半部分

这会最大限度保留原页面中的字体、图片、图形与排版结构，同时把中文插到英文段落下方。

### 双语 EPUB

按页提取段落，生成 XHTML 章节，每段为：

- 英文原文
- 中文翻译

## 注意事项

- 默认使用 Gemini（`google-genai`）联网翻译。
- 如果未配置 `GEMINI_API_KEY`，可临时改用 `--translator-backend google`。
- 首次翻译较慢，重复翻译会命中缓存加速。
- 对复杂多栏排版，PDF 下插翻译会尽量保留结构，但不保证完全像原版。可用 EPUB 版本做小屏阅读对比。
