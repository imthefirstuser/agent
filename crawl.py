from numpy.dtypes import BoolDType
import requests
import json
from bs4 import BeautifulSoup

def fetch_strikingly_docs():
    url = "https://support.strikingly.com/api/v2/help_center/en-us/articles.json"
    response = requests.get(url)
    if response.status_code != 200:
        raise Exception(f"获取文档失败，状态码: {response.status_code}")
    data = response.json()
    docs = []
    for article in data.get("articles", []):
        article_url = article.get("html_url")
        text = article.get("title")
        body = article.get("body")

        docs.append({"text": text,"body":body, "source": article_url})
    return docs