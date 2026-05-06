import chromadb
from sentence_transformers import SentenceTransformer

class Retriever:
    def __init__(self, db_path="checkpoints/chroma_db"):
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.topic_collection = self.chroma_client.get_or_create_collection(name="topic_summaries")
        self.chunk_collection = self.chroma_client.get_or_create_collection(name="raw_chunks")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        
    def retrieve_context(self, query: str, top_k_topics: int = 2) -> str:
        """
        Retrieves relevant conversation context for a given query.
        1. Embed the query.
        2. Search the `topic_summaries` collection for the top K matching topics.
        3. For each matched topic, use its `start_msg` and `end_msg` to fetch
           the corresponding raw chunks from `raw_chunks`.
        4. Concatenate and return the raw chunks as context.
        """
        # Embed query
        query_emb = self.embedder.encode(query).tolist()
        
        # 1. Search for matching topics
        topic_results = self.topic_collection.query(
            query_embeddings=[query_emb],
            n_results=top_k_topics
        )
        
        if not topic_results['documents'] or not topic_results['documents'][0]:
            return "No relevant past conversations found."
            
        metadatas = topic_results['metadatas'][0]
        
        # 2. Fetch raw chunks that fall within the start/end message range of the matched topics
        context_texts = []
        for meta in metadatas:
            start_msg = meta['start_msg']
            end_msg = meta['end_msg']
            
            # Query raw chunks where start_msg >= topic.start_msg and end_msg <= topic.end_msg
            # ChromaDB supports filtering
            chunk_results = self.chunk_collection.get(
                where={
                    "$and": [
                        {"start_msg": {"$gte": start_msg}},
                        {"end_msg": {"$lte": end_msg}}
                    ]
                }
            )
            
            if chunk_results['documents']:
                # Sort them by start_msg just in case
                chunks_with_meta = list(zip(chunk_results['documents'], chunk_results['metadatas']))
                chunks_with_meta.sort(key=lambda x: x[1]['start_msg'])
                
                for doc, m in chunks_with_meta:
                    context_texts.append(doc)
                    
        return "\n...\n".join(context_texts)

if __name__ == "__main__":
    # Quick test
    r = Retriever()
    ctx = r.retrieve_context("What did we talk about yesterday?")
    print("Test Retrieval:")
    print(ctx[:500])
