# DocMind: RAG Q&A over your own documents

![DocMind answering a question](images/demo.png)


Upload PDFs, Markdown or text files, ask questions, and get answers with cited sources.
Includes an evaluation script that measures retrieval hit rate and answer accuracy.

**Stack:** Python, sentence-transformers (embeddings), FAISS (vector search), Claude API (generation), Streamlit (UI)

## Run it
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
streamlit run app.py      # web app
python eval.py            # evaluation
```
Put your own files in `data/` (or upload them in the app), and edit `eval_set.json` with questions about them.

## How it works
1. **Load and chunk** documents into overlapping 500-word pieces
2. **Embed** chunks with `all-MiniLM-L6-v2` and store them in a FAISS index
3. **Retrieve** the top-k chunks most similar to the question
4. **Generate** an answer from only those chunks, with citations

## Ideas to extend (great for interviews)
- Compare chunk sizes and k values using `eval.py` and record the results in a table here
- Add a reranker or hybrid (BM25 + vector) search
- Deploy to Streamlit Community Cloud or Hugging Face Spaces
- Add chat history and streaming responses

## Resume bullet
Built a RAG application (Python, FAISS, sentence-transformers, Claude API) with cited answers and an automated evaluation harness measuring retrieval hit rate and answer accuracy.
