# 🔬 NewsClassificationBERT

A comprehensive news scraping and classification system that combines web scraping with fine-tuned BERT models to automatically discover, filter, and rank news articles related to Green Hydrogen and renewable energy derivatives.

## 🎯 Overview

This project consists of two main components:

1. **🕸️ Web Scraper**: Automatically scrapes news headlines from multiple renewable energy websites
2. **🧠 BERT Classifier**: Uses a fine-tuned DistilBERT model to rate and filter news articles based on personalized preferences

The system was developed to automate the discovery of relevant Green Hydrogen news while learning user preferences through machine learning.

## ✨ Features

- **Multi-source News Scraping**: Automatically extracts headlines from 7 different renewable energy websites
- **Intelligent Filtering**: BERT-based classification with personalized preference learning  
- **Automated Rating System**: Scores articles from 0-1 based on relevance and interest
- **Excel Export**: Saves both raw and filtered results to Excel spreadsheets
- **Containerized Deployment**: Docker support for easy deployment
- **Flexible Architecture**: Modular design for easy extension and maintenance

## 🏗️ Architecture

### Web Scraping Component

The scraper targets the following websites:
- Hydrogen Fuel News
- H2LAC (Latin America Hydrogen Council)
- Global Hydrogen Review  
- El País Sostenible (Uruguay)
- Bioenergy Times
- Hydrogen Insight
- Energía Estratégica

Optionally, it also filters the news that only contain certain keywords from a list

### Machine Learning Component

> **Note**: The BERT-based filtering system is primarily a proof-of-concept and learning exercise. While it demonstrates interesting preference learning capabilities, the small dataset size (690 samples) and single-user training data makes it not be a production-ready solution.

After several weeks of gathering the news, **690 titles** were collected and graded. The goal was to see if the model could learn the preferences of the user. The gradings are a numerical value from **0 to 1**, with:

- `0`: not interesting at all
- `1`: extremely interesting

### Approaches Tested

Two different approaches were tested:

1. **Linear Regression Head**  
   A linear regression head was added to the DISTILBERT model. **Mean Squared Error (MSE)** was selected as the loss function, and the model was trained.
   
2. **Ordinal Regression**  
   Four classes were created based on the gradings of the news articles:
   - `0`: not interesting at all
   - `4`: extremely interesting  
   
   For ordinal regression, the loss was based on the findings in the paper:  
   *Deep Neural Networks for Rank-Consistent Ordinal Regression Based on Conditional Probabilities* – **Shi et al.**

---

It is hard to classify and explain what makes a news article "interesting" versus "very interesting." However, in the case of regression, the model seems to learn that certain words should increase the rating of an article. 

For example, the person that graded the articles is currently based in **Uruguay**. The neural network recognized that articles with the keyword **"Uruguay"** should have a higher score than articles mentioning other countries. 

A simple test was carried out:
- An invented title, not seen by the model, was graded twice:
  1. Ending with "in Uruguay"
  2. Ending with "in India"  

The first example consistently outscored the second one in all tests.

---


### Prerequisites

- Python 3.13+
- CUDA (optional, for GPU acceleration)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/marcemll3110/NewsClassificationBERT.git
   cd NewsClassificationBERT
   ```

2. **Install dependencies using uv (recommended)**
   ```bash
   uv sync
   ```

   Or using pip:
   ```bash
   pip install -r requirements.txt
   ```

## 📁 Project Structure

```
NewsClassificationBERT/
├── main.py                 # Main application entry point
├── bert_regression.py      # BERT model implementation
├── scraping_functions.py   # Web scraping utilities
├── helper_functions.py     # General helper functions
├── build_dataframe_from_excel.py  # Data processing utilities
├── pyproject.toml         # Project configuration
├── Dockerfile            # Container configuration
├── dataset/              # Training data and models
│   ├── dataset_complete_class.pkl
│   ├── dataset_complete.pkl
│   └── NewsCompDataset.xlsx
├── models/               # Trained model checkpoints
│   ├── V1_last_epoch.pt
│   └── V1_smallest_val_loss.pt
└── news/                 # Output directory for scraped news
    └── YYYY-MM-DD_news.xlsx
```

## 📊 Model Performance

The model demonstrates interesting behavior in learning user preferences:

- Successfully identifies geographic preferences (e.g., Uruguay-related articles score higher)
- Learns keyword associations that correlate with user interest
- Achieves consistent scoring patterns across similar article types


### Scraper Settings

- **Websites**: Currently scrapes from:
   - Hydrogen Insight
   - Hydrogen fuel news
   - H2LAC
   - Global hydrogen review
   - El País sostenible
   - Bioenergytimes
   - Hydrogen Insight
   - Energía estratégica

- **Keywords**: Currently filters using the following keywords: "hidrógeno", "energía", "sostenible", "renovable", "hydrogen", "energy", "sustainable", "renewable". The keyword filter can be turned off.
- **Max news per source**: Currently set to 20 articles per website



### BERT Settings

- **Filtering threshold**: Articles with ratings > 0.45 are saved to filtered results





## 📋 To-Do

- More thorough and systematic testing of the model is required.
- The scraper sometimes crashes when a website makes too many redirects. A limit on the number of redirects needs to be implemented.
- Add support for more news sources
- Implement automated model retraining pipeline
- Increase dataset 
- Store the news articles in a database


## 🙏 Acknowledgments

- [Hugging Face](https://huggingface.co/) for providing pre-trained BERT models
- The renewable energy news websites for providing valuable content
- Research paper authors for ordinal regression methodology
- The open-source community for the excellent Python libraries

## 📬 Contact

For questions, suggestions, or collaboration opportunities, please open an issue on GitHub.

---

**⭐ If you find this project useful, please consider giving it a star!**

