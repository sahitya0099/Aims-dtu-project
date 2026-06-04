import json
import os
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from google.genai import types

class PaperIndex:
    def __init__(self, gemini_client=None):
        self.client = gemini_client
        self.chunks = [] # list of dicts: {'paper_id', 'title', 'text', 'chunk_id'}
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = None
        self.bm25_doc_len = []
        self.bm25_avg_doc_len = 0
        self.bm25_doc_freqs = [] # list of dicts for term freqs in each doc
        self.bm25_idf = {}
        self.k1 = 1.5
        self.b = 0.75
        self.embeddings = None # store semantic embeddings if available

    def chunk_paper(self, paper, chunk_words=200, overlap_words=30):
        """
        Chunks paper full text (or abstract) into sections of word limits.
        """
        text = paper['full_text']
        words = text.split()
        if not words:
            return
            
        chunks = []
        i = 0
        while i < len(words):
            chunk_words_slice = words[i:i + chunk_words]
            chunk_text = " ".join(chunk_words_slice)
            chunks.append(chunk_text)
            if i + chunk_words >= len(words):
                break
            i += chunk_words - overlap_words
            
        for chunk_idx, chunk_text in enumerate(chunks):
            self.chunks.append({
                'paper_id': paper['id'],
                'title': paper['title'],
                'text': chunk_text,
                'chunk_id': f"{paper['id']}_c{chunk_idx}"
            })

    def build_index(self, corpus_path):
        """
        Builds both the BM25 lexical index and the TF-IDF / Gemini semantic index.
        """
        if not os.path.exists(corpus_path):
            print(f"Corpus file {corpus_path} not found.")
            return False
            
        with open(corpus_path, 'r', encoding='utf-8') as f:
            corpus = json.load(f)
            
        self.chunks = []
        for paper in corpus:
            self.chunk_paper(paper)
            
        if not self.chunks:
            print("No chunks created.")
            return False
            
        print(f"Index built with {len(self.chunks)} chunks from {len(corpus)} papers.")
        
        # Build TF-IDF (used for fallback semantic search and lexical vocabulary)
        chunk_texts = [c['text'] for c in self.chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(chunk_texts)
        
        # Build BM25 Index parameters
        self.bm25_doc_len = [len(text.split()) for text in chunk_texts]
        self.bm25_avg_doc_len = np.mean(self.bm25_doc_len)
        
        self.bm25_doc_freqs = []
        doc_count = len(chunk_texts)
        df = {} # term document frequencies
        
        for text in chunk_texts:
            freqs = {}
            words = re.findall(r'\b\w+\b', text.lower())
            for word in words:
                freqs[word] = freqs.get(word, 0) + 1
            self.bm25_doc_freqs.append(freqs)
            
            # Record document frequency for idf
            for word in freqs.keys():
                df[word] = df.get(word, 0) + 1
                
        # Calculate BM25 IDF
        for word, count in df.items():
            # BM25 IDF formulation
            self.bm25_idf[word] = np.log((doc_count - count + 0.5) / (count + 0.5) + 1)
            
        # Optional: Generate Semantic Embeddings via Gemini API
        if self.client:
            print("Generating semantic embeddings via Gemini API...")
            try:
                embeddings_list = []
                # Batch processing chunks to prevent rate limit
                batch_size = 50
                for i in range(0, len(chunk_texts), batch_size):
                    batch = chunk_texts[i:i + batch_size]
                    response = self.client.models.embed_content(
                        model="text-embedding-004",
                        contents=batch
                    )
                    # Handle response embeddings
                    for emb in response.embeddings:
                        embeddings_list.append(emb.values)
                self.embeddings = np.array(embeddings_list)
                print("Semantic embeddings generated successfully.")
            except Exception as e:
                print(f"Error generating Gemini embeddings: {e}. Falling back to TF-IDF for semantic similarity.")
                self.embeddings = None
        else:
            print("No Gemini client provided. Local TF-IDF will be used as a fallback for semantic similarity.")
            
        return True

    def get_bm25_scores(self, query):
        """
        Calculates BM25 scores for all chunks against a query.
        """
        words = re.findall(r'\b\w+\b', query.lower())
        scores = np.zeros(len(self.chunks))
        
        for idx, freqs in enumerate(self.bm25_doc_freqs):
            doc_len = self.bm25_doc_len[idx]
            score = 0
            for word in words:
                if word in freqs:
                    f = freqs[word]
                    idf = self.bm25_idf.get(word, 0)
                    numerator = idf * f * (self.k1 + 1)
                    denominator = f + self.k1 * (1 - self.b + self.b * doc_len / self.bm25_avg_doc_len)
                    score += numerator / denominator
            scores[idx] = score
            
        return scores

    def get_tfidf_scores(self, query):
        """
        Fallback TF-IDF similarity (cosine similarity).
        """
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        return sims

    def get_gemini_semantic_scores(self, query):
        """
        Calculates cosine similarity using Gemini API embeddings.
        """
        if self.embeddings is None or not self.client:
            return self.get_tfidf_scores(query)
            
        try:
            response = self.client.models.embed_content(
                model="text-embedding-004",
                contents=query
            )
            query_embedding = np.array(response.embeddings[0].values).reshape(1, -1)
            # Compute cosine similarity manually
            dot_product = np.dot(self.embeddings, query_embedding.T).flatten()
            norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
            sims = dot_product / (norms + 1e-10)
            return sims
        except Exception as e:
            print(f"Gemini embedding call failed: {e}. Falling back to TF-IDF.")
            return self.get_tfidf_scores(query)

    def reciprocal_rank_fusion(self, rank_list_lexical, rank_list_semantic, k_rrf=60):
        """
        Reciprocal Rank Fusion (RRF) to combine lexical and semantic ranks.
        rank_list_lexical: list of chunk indices sorted by lexical score (highest first)
        rank_list_semantic: list of chunk indices sorted by semantic score (highest first)
        """
        rrf_scores = {}
        
        # Score lexical
        for rank, idx in enumerate(rank_list_lexical):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_rrf + rank + 1)
            
        # Score semantic
        for rank, idx in enumerate(rank_list_semantic):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_rrf + rank + 1)
            
        # Sort by RRF score descending
        sorted_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        return sorted_indices, rrf_scores

    def search(self, query, k=5, hybrid=True, use_semantic=True):
        """
        Searches the index and returns the top k chunks.
        """
        if not self.chunks:
            return []
            
        lexical_scores = self.get_bm25_scores(query)
        lexical_ranks = np.argsort(lexical_scores)[::-1]
        
        if not use_semantic:
            # Lexical only
            results = []
            for idx in lexical_ranks[:k]:
                chunk = self.chunks[idx].copy()
                chunk['score'] = float(lexical_scores[idx])
                results.append(chunk)
            return results
            
        semantic_scores = self.get_gemini_semantic_scores(query)
        semantic_ranks = np.argsort(semantic_scores)[::-1]
        
        if not hybrid:
            # Semantic only
            results = []
            for idx in semantic_ranks[:k]:
                chunk = self.chunks[idx].copy()
                chunk['score'] = float(semantic_scores[idx])
                results.append(chunk)
            return results
            
        # Hybrid search using RRF
        sorted_indices, rrf_scores = self.reciprocal_rank_fusion(lexical_ranks, semantic_ranks)
        
        results = []
        for idx in sorted_indices[:k]:
            chunk = self.chunks[idx].copy()
            chunk['score'] = float(rrf_scores[idx])
            chunk['lexical_score'] = float(lexical_scores[idx])
            chunk['semantic_score'] = float(semantic_scores[idx])
            results.append(chunk)
            
        return results
