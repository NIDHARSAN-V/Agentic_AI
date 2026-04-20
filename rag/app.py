from flask import Flask, render_template, request, jsonify
import requests
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from groq import Groq

app = Flask(__name__)

client = Groq(api_key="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")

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
    pmids = search_pubmed(query, n)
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

    return index, texts, model


def groq_generate(prompt):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a helpful medical assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )

    return response.choices[0].message.content


def llm_output(query):
    prompt = f"""
    Rewrite the following medical query to be more precise for PubMed search.

    Query: {query}

    Return only the improved query.
    """
    return groq_generate(prompt)


def retrieve(query, index, texts, model, k=3):
    query_vec = model.encode([query]).astype('float32')
    distances, indices = index.search(query_vec, k)
    return [texts[i] for i in indices[0]]


def generate_answer(query, retrieved_docs):
    context = "\n\n".join(
        [f"[{i+1}] {doc}" for i, doc in enumerate(retrieved_docs)]
    )

    prompt = f"""
Answer the question using the context.

For every statement, cite the source number correctly.

Context:
{context}

Question:
{query}

Answer:
"""
    return groq_generate(prompt)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    user_query = request.form.get("query")

    improved_query = llm_output(user_query)
    articles = pubmed_pipeline(improved_query, n=10)

    if not articles:
        return jsonify({"error": "No articles found"})

    index, texts, model = load_into_vectorstore(articles)
    retrieved_docs = retrieve(improved_query, index, texts, model, 10)

    answer = generate_answer(user_query, retrieved_docs)

    return jsonify({
        "improved_query": improved_query,
        "answer": answer,
        "docs": retrieved_docs
    })


if __name__ == "__main__":
    app.run(debug=True)