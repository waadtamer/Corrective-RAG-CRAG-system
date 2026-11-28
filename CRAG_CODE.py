from langchain_community.document_loaders  import PyPDFLoader,DirectoryLoader,TextLoader,CSVLoader
loadee1=PyPDFLoader("ai-tecuci-WIRE.pdf")
loadee2=PyPDFLoader("Retrieval-Augmented_Generation_RAG.pdf")
loadee3=PyPDFLoader("What_Is_an_agent.pdf")
doc1=loadee1.load()
doc2=loadee2.load()
doc3=loadee3.load()
docs=doc1+doc2+doc3
print(len(doc1))
print(len(doc2))
print(len(doc3))
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List
class Embaddinggcoo:
    def __init__(self,model_name :str = "all-MiniLM-L6-v2"):
        self.model_name=model_name
        self.model=None
        self._load_model()
    def _load_model(self):
        try:
            print(f"loading model is done")
            self.model=SentenceTransformer(self.model_name)
        except Exception as e:
                print(f"model failed")
                raise

    def generate_embedding(self, text: List[str]) -> np.ndarray:
        if not self.model:
             raise ValueError("Model not loaded")
        embeddings = self.model.encode(
              text,
              show_progress_bar=True
              )
        print(f"shape of generating embedding is {embeddings.shape}")
        return embeddings
    def get_embedding_dimension(self) -> int:
            if not self.model:
                raise ValueError("model not loaded")
            return self.model.get_sentence_embedding_dimension()
embeddingoo=Embaddinggcoo ()
embeddingoo

from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter=RecursiveCharacterTextSplitter()
chunk_size=5000
chunk_overlap=200
seperator=["\n\n","\n",".","",""]
chunks=splitter.split_documents(docs)
print(f"pages: {len(docs)}-> chunks:{len(chunks)}")
textt=[c.page_content for c in chunks]
embedding= embeddingoo.generate_embedding(textt)
print(embedding.shape)

embedding = embeddingoo.generate_embedding(textt)
import chromadb
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
client = chromadb.PersistentClient(path=os.path.join(BASE_DIR, "chroma_db"))
collection = client.get_or_create_collection("CRag",
    metadata={"hnsw:space":"cosine"}
)
collection.add(

    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=textt,
    embeddings=embedding.tolist(),
    metadatas=[
        {k: v for k, v in c.metadata.items()
         if isinstance(v, (str, int, float, bool))}
        for c in chunks
    ]
)
print(len(chunks), len(textt), embedding.shape)
print([(col.name, col.count()) for col in client.list_collections()])
query="What is agent?"
q_vec=embeddingoo.generate_embedding([query])
results=collection.query(query_embeddings=q_vec.tolist(), n_results=8)
for doc, meta, dist in zip(results["documents"][0],results['metadatas'][0],results['distances'][0]):
    print(f"distance:{dist:.3f}| page:{meta.get('page')}")
    print(doc[:300],"\n---")
for i, doc in enumerate(results["documents"][0]):
    metadata = results["metadatas"][0][i]

    print(f"Result {i+1}")
    print("Source:", metadata.get("source"))
    print("Page:", metadata.get("page"))
    print("Content:", doc[:300])
    print("-" * 50)

class RetrivelEvaluatoor:
     def __init__(self):
          pass
     def  precision_at_k(self,retrieved_ids,relevant_ids,k):
          retrieved=retrieved_ids[:k]
          relevant_retrieved=set(retrieved) & (relevant_ids)
          precision=len(relevant_retrieved)/ k
          return precision
     def recall_at_k(self,retrieved_ids,relevant_ids,k):
          retrieved=retrieved_ids[:k]
          relevant_retrieved=set(retrieved) & (relevant_ids)
          recall=len(relevant_retrieved)/len(relevant_ids)
          return recall
     def f1_score(self,precision,recall):
          if precision + recall == 0 :
               return 0
          return 2 * (precision * recall)/(precision + recall)

context = "\n\n".join(results["documents"][0])

prompt = f"""Answer the question based on the context below.
The answer is present in the context, so find it carefully.
Do not say "I don't know" if the context contains the answer.

Context:
{context}

Question: {query}
Answer:"""

from google import genai

client = genai.Client(api_key="حط هنا ال api key بتاعك")

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)
print(response.text)

class LLMEvaluator:
     def __init(self , llm):
          self.llm=llm
     def evaluate_faithfulness(self, context, answer):
          pass
     def evaluate_relevancy(self, context, answer):
          pass
     def evaluate_correctness(self, context, answer):
          pass
     def evaluate_completeness(self, question, answer,ground_truth):
          pass
