"""
Scraping functions
"""
import os
import bs4
import requests
import pandas as pd
import datetime

from helper_functions import save_df_as_xlsx


DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
}


def check_complete_url(website_url, link):
    """
    Checks if the link is complete or relative

    Parameters:
    website_url (str): The website where the link was found
    link (str): The link to access

    Returns:
    full_url (str): The full url of the link
    """
    if link is not None:
        full_url = ""
        if link[:5] != "https":
            full_url = website_url + link
        else:
            full_url = link
        return full_url
    else:
        return " "


def contains_keyword(text, keywords):
    """
    Checks if the text contains at least one of the keywords. If there are no keywords, it returns True
    Args:
    Text (str): Text to be checked for the keywords
    keywords(list): List of keyword strings
    Returns:
    True if at least one keyword in text, else False
    """
    if keywords is None:
        return True
    else:
        text = text.lower()
        for keyword in keywords:
            keyword = keyword.lower()
            if str(keyword + " ") in text or str(" " + keyword) in text:
                return True
        return False


def extract_link_from_tag(tag):
    """
    Extract the href from a heading tag, handling both patterns:
      Pattern 1: <h2><a href="...">text</a></h2>  (child <a>)
      Pattern 2: <a href="..."><h4>text</h4></a>   (parent <a>)

    Returns the href string or None.
    """
    # Pattern 1: <a> is a child of the heading tag
    child_a = tag.find("a")
    if child_a and child_a.get("href"):
        return child_a["href"]

    # Pattern 2: <a> is a parent of the heading tag
    parent = tag.parent
    if parent and parent.name == "a" and parent.get("href"):
        return parent["href"]

    return None


def find_news_article_titles(website_url, txt_write, max_amount_of_news, keywords):
    """
    Scrapes the desired website url and filters the news according to the keywords.

    Args:
    website_url (str): The website to be scraped
    txt_write (str): Txt file to write the filtered news
    max_amount_of_news (int): Maximum number of news to filter from the given website
    keywords (list): List of keywords to filter

    Returns: List of dictionaries with the news headlines and urls
    """

    news = []

    try:
        req = requests.get(website_url, headers=DEFAULT_HEADERS, timeout=15)
        website = req.text
    except requests.RequestException as e:
        print(f"Could not access {website_url}: {e}")
        return news

    soup = bs4.BeautifulSoup(website, "html.parser")

    tags = soup.find_all(["h2", "h3", "h4"])

    matched = 0
    header_written = False
    for link in tags:
        if matched >= max_amount_of_news:
            break

        text = link.get_text()
        if not contains_keyword(text, keywords):
            continue

        if not header_written:
            with open(txt_write, "a", encoding="utf-8") as f:
                f.write(website_url)
                f.write("\n")
            header_written = True

        url = None
        href = extract_link_from_tag(link)
        if href:
            url = check_complete_url(website_url, href)

        with open(txt_write, "a", encoding="utf-8") as f:
            f.write(text.strip())
            f.write("\n")
            if url:
                f.write(url)
            f.write("\n")

        news.append({"text": text.strip(), "url": url})
        matched += 1

    if header_written:
        with open(txt_write, "a", encoding="utf-8") as f:
            f.write("\n")

    return news


def scrape_and_save(websites, news_folder_path, keywords=None, max_amount_of_news=20):
    """
    Scrape the provided websites for news articles and save the results as a txt and as an Excel file.

    Args:
        websites (list): A list of website URLs to scrape for news articles.
        news_folder_path (str): The path to the folder where the news articles will be saved.
        keywords (list): A list of keywords to filter the news articles.
    Returns:
        news_dataframe (pd.DataFrame): A DataFrame containing the scraped news articles.

    The function performs the following steps:
    1. Initializes an empty list to store news articles and a dictionary to store results by website.
    2. Creates a text file to log the news articles.
    3. Iterates over each website, scrapes the news articles, and updates the dictionary and list.
    4. Saves the news articles to a pickle file.
    5. Saves the news articles to an Excel file.
    6. Adjusts the column width in the Excel file for better readability.
    """


    news = []


    ## Create the txt file
    filename = os.path.join(news_folder_path, f"{datetime.datetime.today().strftime('%Y-%m-%d')}_news.txt")
    with open(filename, "w") as f:
        f.write(filename)
        f.write("\n")

    for website in websites:
        results = find_news_article_titles(website, filename, max_amount_of_news, keywords)
        for element in results:
            news.append(element)


    # save an Excel file with the unfiltered news
    excel_path = os.path.join(news_folder_path, f"{datetime.datetime.today().strftime('%Y-%m-%d')}_news.xlsx")
    news_dataframe = pd.DataFrame(news)

    save_df_as_xlsx(news_dataframe, excel_path)

    return news_dataframe
