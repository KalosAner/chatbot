import argparse
import pickle
import requests
from bs4 import BeautifulSoup
from langchain.vectorstores import FAISS
# from langchain.embeddings import OpenAIEmbeddings
from langchain_community.embeddings import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
import xmltodict
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
api_base = "https://api.chatanywhere.org/v1"
openai_api_key = "sk-2VHtNkY4eRcRgsQ1VHtXVBcyNx2xXi2gQINTs2fgOUlzeo9l"

def clean_html(html_content):
    soup = BeautifulSoup(html_content, "html.parser")
    text = soup.get_text(separator=' ')
    return ' '.join(text.split())


def extract_text_from(url):
    html = requests.get(url).text
    soup = BeautifulSoup(html, features="html.parser")
    text = soup.get_text()

    lines = (line.strip() for line in text.splitlines())
    return '\n'.join(line for line in lines if line)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Embedding website content')
    parser.add_argument('-m', '--mode', type=str, choices=['sitemap', 'zendesk'], default='zendesk',
                        help='Mode for data extraction: sitemap or zendesk')
    parser.add_argument('-s', '--sitemap', type=str, required=False,
                        help='URL to your sitemap.xml', default='https://www.paepper.com/sitemap.xml')
    parser.add_argument('-f', '--filter', type=str, required=False,
                        help='Text which needs to be included in all URLs which should be considered',
                        default='https://www.paepper.com/blog/posts')
    parser.add_argument('-z', '--zendesk', type=str, required=False,
                        help='URL to your zendesk api',
                        default='https://support.strikingly.com/api/v2/help_center/en-us/articles.json')
    args = parser.parse_args()

    if args.mode == 'sitemap':
        r = requests.get(args.sitemap)
        xml = r.text
        raw = xmltodict.parse(xml, verify=False)

        pages = []
        for info in raw['urlset']['url']:
            # info example: {'loc': 'https://www.paepper.com/...', 'lastmod': '2021-12-28'}
            url = info['loc']
            if args.filter in url:
                pages.append({'text': extract_text_from(url), 'source': url})
    else:  # args.mode == 'zendesk'
        # 处理Zendesk API的分页
        pages = []
        next_page = args.zendesk
        
        while next_page:
            r = requests.get(next_page, verify=False)
            data = r.json()
            articles = data.get('articles', [])
            
            for article in articles:
                pages.append({
                    "text": clean_html(article['body']), 
                    "source": article['html_url']
                })
            
            # 检查是否有下一页
            next_page = data.get('next_page', None)

    text_splitter = CharacterTextSplitter(chunk_size=1500, separator="\n")
    docs, metadatas = [], []
    for page in pages:
        splits = text_splitter.split_text(page['text'])
        docs.extend(splits)
        metadatas.extend([{"source": page['source']}] * len(splits))
        print(f"Split {page['source']} into {len(splits)} chunks")

    store = FAISS.from_texts(docs, OpenAIEmbeddings(model="text-embedding-ada-002",openai_api_base="https://api.chatanywhere.org/v1",openai_api_key=openai_api_key), metadatas=metadatas)
    with open("faiss_store.pkl", "wb") as f:
        pickle.dump(store, f)