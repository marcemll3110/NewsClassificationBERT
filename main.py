
"""
Main script for scraping news and applying BERT-based filtering.
"""

import os
import datetime
import torch
from bert_regression import BERTModel
from scraping_functions import scrape_and_save
from helper_functions import save_df_as_xlsx



# --- Configuration ---
WEBSITES = [
    "https://www.hydrogenfuelnews.com",
    "https://h2lac.org/noticias",
    "https://www.globalhydrogenreview.com",
    "https://www.elpais.com.uy/sostenible",
    "https://bioenergytimes.com/",
    "https://www.hydrogeninsight.com/latest",
    "https://www.energiaestrategica.com/"
]

KEYWORDS_FOR_FILTERING_NEWS = ["hidrógeno", "energía", "sostenible", "renovable", "hydrogen", "energy", "sustainable", "renewable"]
MAX_NEWS_PER_SOURCE = 20
RATING_THRESHOLD = 0.45
MODEL_CHECKPOINT = "V1_smallest_val_loss.pt"



# --- Paths ---
ROOT = os.path.dirname(os.path.abspath(__file__))
NEWS_FOLDER = os.path.join(ROOT, "news")
MODELS_FOLDER = os.path.join(ROOT, "models")




def main(filter_with_bert=True, keywords=None):
    """Scrape news, apply BERT filter, and save results."""
    # Scrape news from the configured websites
    news_df = scrape_and_save(WEBSITES, NEWS_FOLDER, max_amount_of_news=MAX_NEWS_PER_SOURCE, keywords=keywords)
    print(news_df)

    # Prepare output file paths
    today_str = datetime.datetime.today().strftime('%Y-%m-%d')
    excel_path = os.path.join(NEWS_FOLDER, f"{today_str}_news.xlsx")
    filtered_excel_path = os.path.join(NEWS_FOLDER, f"{today_str}_filtered_news.xlsx")
    
    if filter_with_bert == False:
        # Save unfiltered news to Excel
        save_df_as_xlsx(news_df, excel_path)
        print("News saved to:", excel_path)
        return
    # Load BERT model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bert_model = BERTModel(name="V1", device=device)
    checkpoint_path = os.path.join(MODELS_FOLDER, MODEL_CHECKPOINT)
    bert_model.load_checkpoint(checkpoint_path)
    bert_model.model.eval()

    # Predict ratings for news headlines
    headlines = list(news_df["text"])
    predictions = bert_model.predict_message(headlines)
    predictions = predictions.detach().cpu().numpy()
    news_df["ratings"] = predictions

    print(news_df)

    # Filter news by rating threshold
    filtered_news = news_df[news_df["ratings"] > RATING_THRESHOLD]

    # Save results
    save_df_as_xlsx(news_df, excel_path)  # Save all news with ratings
    save_df_as_xlsx(filtered_news, filtered_excel_path)  # Save filtered news




if __name__ == "__main__":
    main(filter_with_bert=True, keywords=KEYWORDS_FOR_FILTERING_NEWS)  # Set to False to skip BERT filtering


