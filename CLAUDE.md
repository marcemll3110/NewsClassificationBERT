# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

NewsClassificationBERT is an automated news scraping and classification system that combines web scraping with a fine-tuned DistilBERT regression model. The system scrapes renewable energy news headlines from 7 websites, rates each article (0-1 scale) based on learned user preferences, and exports filtered results to Excel.

**Important**: The BERT model was trained on 690 manually-graded articles by a single user as a proof-of-concept. It successfully learns geographic preferences (e.g., Uruguay-related articles score higher) and keyword associations, but is not production-ready due to limited dataset size.

## Package Management

This project uses **uv** (not pip) for dependency management:

```bash
# Install dependencies
uv sync

# Run the main script
uv run python main.py
```

## Running the Application

### Standard Usage (with BERT filtering)
```bash
uv run python main.py
```
This will:
1. Scrape up to 20 headlines per source (7 websites total)
2. Filter scraped articles by keywords: "hidrógeno", "energía", "sostenible", "renovable", "hydrogen", "energy", "sustainable", "renewable"
3. Load the trained model from `models/V1_smallest_val_loss.pt`
4. Rate all articles (0-1 scale)
5. Filter articles with rating > 0.45
6. Save two Excel files to `news/`:
   - `YYYY-MM-DD_news.xlsx` (all scraped articles with ratings)
   - `YYYY-MM-DD_filtered_news.xlsx` (only high-rated articles)

### Without BERT Filtering
To run only scraping with keyword filtering (no BERT):
```python
# In main.py, change line 83 to:
main(filter_with_bert=False, keywords=KEYWORDS_FOR_FILTERING_NEWS)
```

### Without Any Filtering
To scrape all articles without keyword or BERT filtering:
```python
main(filter_with_bert=False, keywords=None)
```

## Training a New Model

To train the model from scratch:

```python
from bert_regression import BERTModel
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = BERTModel(name="V2", device=device)

# The dataset must be a pickle file with structure:
# {'encodings': {'input_ids': [...], 'attention_mask': [...]}, 'labels': [...]}
history = model.train_regression_model(
    dataset_path="dataset/dataset_complete.pkl",
    train_ratio=0.8,
    batch_size=32,
    learning_rate=1e-4,
    num_epochs=10,
    checkpoint_dir='models',
    warmup_ratio=0.1
)
```

This will save two checkpoints in `models/`:
- `V2_smallest_val_loss.pt` (best model during training)
- `V2_last_epoch.pt` (final epoch)

To prepare training data from Excel, use `build_dataframe_from_excel.py` to tokenize and pickle the dataset.

## Docker Usage

```bash
# Build the image
docker build -t newsclassificationbert .

# Run the container
docker run -v $(pwd)/news:/app/news newsclassificationbert
```

The container will execute `main.py` with default settings and mount `news/` to persist output files.

## Architecture

### Pipeline Flow
```
Scraping → Keyword Filtering (optional) → BERT Rating → Threshold Filter → Excel Export
```

### Core Components

**`main.py`** — Entry point and orchestration
- Configuration constants: `WEBSITES`, `KEYWORDS_FOR_FILTERING_NEWS`, `MAX_NEWS_PER_SOURCE`, `RATING_THRESHOLD`, `MODEL_CHECKPOINT`
- `main(filter_with_bert=True, keywords=None)` — main pipeline function

**`scraping_functions.py`** — Web scraping logic
- `scrape_and_save(websites, news_folder_path, keywords=None, max_amount_of_news=20)` — scrapes all websites and returns DataFrame
- `find_news_article_titles(website_url, txt_write, max_amount_of_news, keywords)` — extracts h2/h3 headlines from a single site
- `contains_keyword(text, keywords)` — case-insensitive keyword matching with word boundaries

**`bert_regression.py`** — Model architecture and training
- `DistilBertForRegression` — Custom model: DistilBERT → mean pooling → Linear(768→64) → LayerNorm → Dropout(0.4) → GELU → Linear(64→1) → clamp [0,1]
- `BERTModel` — High-level wrapper with:
  - `predict_message(pred_text)` — Batch inference for headlines
  - `train_regression_model(...)` — Full training loop with MSE loss, OneCycleLR scheduler, gradient clipping (max_norm=1.0), 80/20 train/val split
  - `load_checkpoint(checkpoint_path)` — Load trained model
- `RegressionDataset` — PyTorch Dataset for training

**`helper_functions.py`** — `save_df_as_xlsx(df, path)` — Excel export with auto-adjusted column widths

**`build_dataframe_from_excel.py`** — Tokenizes raw Excel data and saves as pickle for training

### Experimental Code
The `obs/` folder contains an abandoned ordinal regression approach using CORN loss (coral_pytorch). This was tested but not used in the final system.

## Configuration Guide

### Adjusting the Rating Threshold
In `main.py`, change `RATING_THRESHOLD` (default 0.45):
```python
RATING_THRESHOLD = 0.50  # More selective filtering
```

### Using a Different Model Checkpoint
In `main.py`, change `MODEL_CHECKPOINT`:
```python
MODEL_CHECKPOINT = "V1_last_epoch.pt"  # Use final epoch instead of best validation
```

### Adding/Removing Websites
Edit the `WEBSITES` list in `main.py`. The scraper targets h2/h3 tags from these 7 sites:
- Hydrogen Fuel News, H2LAC, Global Hydrogen Review, El País Sostenible, Bioenergy Times, Hydrogen Insight, Energía Estratégica

### Modifying Keywords
Edit `KEYWORDS_FOR_FILTERING_NEWS` in `main.py`. Keywords are matched case-insensitively with word boundaries (e.g., "hydrogen " or " hydrogen").

### Changing Max Articles per Source
In `main.py`, change `MAX_NEWS_PER_SOURCE` (default 20).

## Known Issues

- The scraper may crash when websites make too many redirects. A redirect limit needs to be implemented.
- The model is trained on a single user's preferences and a small dataset (690 samples), so generalization is limited.

## Model Behavior

The trained model exhibits learned preferences:
- **Geographic bias**: Articles mentioning "Uruguay" score higher than those mentioning other countries (trained on Uruguay-based user's preferences)
- **Keyword associations**: Learns which words correlate with user interest beyond simple keyword matching
- **Consistent scoring**: Similar article types receive similar ratings

Example: An invented headline ending with "in Uruguay" will consistently outscore the same headline ending with "in India".
