# Corrective-RAG-CRAG-system
An end-to-end Corrective RAG (CRAG) system for intelligent PDF document question answering, featuring semantic search, embeddings, ChromaDB vector storage, retrieval evaluation, and LLM response evaluation, integrated into an interactive Streamlit application.
Corrective RAG (CRAG) – Document Question Answering

Project Overview

A Corrective Retrieval-Augmented Generation (CRAG) system designed to answer questions based on uploaded PDF documents.

The project combines document processing, semantic search, vector storage, retrieval evaluation, and LLM-based answer generation and evaluation through an interactive Streamlit application.

Project Workflow

1. Document Loading

* Loaded multiple PDF documents using LangChain Community.
* Extracted document content and metadata, including page information.

2. Text Chunking

* Split documents into smaller text chunks using RecursiveCharacterTextSplitter.
* Prepared the chunks for embedding generation and retrieval.

3. Embedding Generation

* Used the all-MiniLM-L6-v2 Sentence Transformer model.
* Converted text chunks into numerical vector representations (Embeddings).

4. Vector Database

* Stored document chunks and their embeddings in ChromaDB.
* Used cosine similarity for semantic retrieval.

5. Retrieval Evaluation

Evaluated retrieval performance using:

* Precision@K: Measures the proportion of retrieved chunks that are relevant.
* Recall@K: Measures how many of the relevant chunks were successfully retrieved.
* F1-Score: Combines precision and recall into a single metric.

6. LLM Evaluation

Evaluated generated answers using an LLM-as-a-Judge approach across four dimensions:

* Faithfulness: Checks whether the answer is supported by the retrieved context.
* Answer Relevancy: Measures how relevant the answer is to the user’s question.
* Answer Correctness: Compares the generated answer against a reference answer.
* Completeness: Evaluates whether the answer covers the important aspects of the question.

7. Streamlit Application

* Built an interactive user interface using Streamlit.
* Integrated the document retrieval and answer generation workflow.
* Connected the application components to provide a complete document question-answering experience.

Technologies Used

* Python
* Streamlit
* LangChain Community
* Sentence Transformers
* ChromaDB
* Google Gemini API
* NumPy
* PyPDF

Key Learning Outcomes

* Implementing an end-to-end RAG pipeline.
* Working with document loaders, text splitting, and embeddings.
* Building semantic retrieval using vector databases.
* Evaluating retrieval performance using Precision, Recall, and F1-Score.
* Evaluating LLM-generated responses using multiple quality metrics.
* Building and integrating an interactive application with Streamlit.
* Understanding and implementing the Corrective RAG workflow.



https://github.com/user-attachments/assets/3905f4ba-72b1-42b9-bcf1-f83355d38228

