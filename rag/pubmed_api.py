import requests
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from langchain_community.llms import Ollama

llm = Ollama(model="qwen3:1.7b")


BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
API_KEY = "0b32d6bb4ddec4c84bc637873cd79788e709"



def search_pubmed(query: str, retmax: int = 10) -> List[str]:
    url = BASE_URL + "esearch.fcgi"

    params = {
        "db": "pubmed",
        "term": query,
        "retmax": retmax,
        "retmode": "json"
    }

    if API_KEY:
        params["api_key"] = API_KEY

    response = requests.get(url, params=params)
    response.raise_for_status()

    data = response.json()
    return data["esearchresult"]["idlist"]



def fetch_details(pmids: List[str]) -> str:
    url = BASE_URL + "efetch.fcgi"

    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml"
    }

    if API_KEY:
        params["api_key"] = API_KEY

    response = requests.get(url, params=params)
    response.raise_for_status()

    return response.text


def parse_articles(xml_data: str) -> List[Dict]:
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml_data)
    articles = []

    for article in root.findall(".//PubmedArticle"):
        title = article.findtext(".//ArticleTitle")
        abstract = " ".join([
            elem.text or "" for elem in article.findall(".//AbstractText")
        ])

        if title and abstract:
            articles.append({
                "title": title,
                "abstract": abstract
            })

    return articles



def pubmed_pipeline(query: str, n: int = 5):
    print(f"\nSearching for: {query}")

    pmids = search_pubmed(query, n)
    print("PMIDs:", pmids)

    xml_data = fetch_details(pmids)
    articles = parse_articles(xml_data)

    return articles


def load_into_vectorstore(results):
    model = SentenceTransformer('all-MiniLM-L6-v2')

    texts = [
        paper["title"] + " " + paper["abstract"]
        for paper in results
    ]

    embeddings = model.encode(texts)
    embeddings = np.array(embeddings).astype('float32')

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    print("Index size:", index.ntotal)

    return index, texts, model



def llm_output(query):
    prompt = f"""
Rewrite the following medical query to be more precise for PubMed search.

Query: {query}

Return only the improved query.
"""
    return llm.invoke(prompt).strip()



def retrieve(query, index, texts, model, k=3):
    query_vec = model.encode([query]).astype('float32')

    distances, indices = index.search(query_vec, k)
    index.remove
    return [texts[i] for i in indices[0]]


def generate_answer(query, retrieved_docs):
    context = "\n\n".join(retrieved_docs)

    prompt = f"""
You are a medical assistant.

Use the context below to answer the question.

Context:
{context}

Question:
{query}

Answer clearly:
"""
    return llm.invoke(prompt)



def main():
    query = input("Enter your query: ")

    improved_query = llm_output(query)
    print("\nImproved Query:", improved_query)

   
    articles = pubmed_pipeline(improved_query, n=10)

    if not articles:
        print("No articles found.")
        return

    
    for i, paper in enumerate(articles, 1):
        print(f"\nPaper {i}")
        print("Title:", paper["title"])
        print("Abstract:", paper["abstract"][:200], "...")

   
    index, texts, model = load_into_vectorstore(articles)

    retrieved_docs = retrieve(improved_query, index, texts, model, 5)

    print("\nTop Retrieved Docs:")
    for doc in retrieved_docs:
        print(doc[:200], "\n")

   
    answer = generate_answer(query, retrieved_docs)

    print("\nFinal Answer:\n", answer)



if __name__ == "__main__":
    main()