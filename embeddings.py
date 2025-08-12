"""
Embeddings module for the Multimodal RAG Pipeline.

This module handles the generation of embeddings for processed documents
and their storage in ChromaDB for efficient retrieval using langchain-chroma.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.schema.embeddings import Embeddings
import tiktoken

from utils import create_safe_metadata

logger = logging.getLogger(__name__)


def create_embeddings_client(config: Any) -> OpenAIEmbeddings:
    """
    Create and configure OpenAI embeddings client.
    
    Args:
        config: Configuration object with embedding settings.
        
    Returns:
        Configured OpenAIEmbeddings client.
        
    Raises:
        ValueError: If API key is not configured.
    """
    if not config.llm.api_key or config.llm.api_key == "None":
        raise ValueError("OPENAI_API_KEY environment variable is not set.")
    
    return OpenAIEmbeddings(
        model=config.chroma.embedding_model,
        openai_api_key=config.llm.api_key
    )


def create_chroma_client(
    config: Any,
    embeddings: Optional[Embeddings] = None
) -> Chroma:
    """
    Create and configure ChromaDB client using langchain-chroma.
    
    Args:
        config: Configuration object with ChromaDB settings.
        embeddings: Optional embeddings client. If not provided, creates one.
        
    Returns:
        Configured ChromaDB client.
    """
    if embeddings is None:
        embeddings = create_embeddings_client(config)
    
    return Chroma(
        persist_directory=config.chroma.persist_directory,
        embedding_function=embeddings,
        collection_name=config.chroma.collection_name
    )


def generate_embeddings(
    documents: List[Document],
    config: Any,
    batch_size: int = 100
) -> List[Document]:
    """
    Generate embeddings for documents and prepare them for ChromaDB storage.
    
    Args:
        documents: List of documents to generate embeddings for.
        config: Configuration object.
        batch_size: Number of documents to process in each batch.
        
    Returns:
        List of documents with embeddings prepared for storage.
        
    Raises:
        Exception: If there's an error during embedding generation.
    """
    logger.info(f"Generating embeddings for {len(documents)} documents...")
    
    try:
        embeddings_client = create_embeddings_client(config)
        
        # Process documents in batches
        processed_docs = []
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(len(documents) + batch_size - 1)//batch_size}")
            
            # Extract text content for embedding
            texts = [doc.page_content for doc in batch]
            
            # Generate embeddings
            embeddings = embeddings_client.embed_documents(texts)
            
            # Update documents with embeddings
            for doc, embedding in zip(batch, embeddings):
                # Create safe metadata for ChromaDB
                safe_metadata = create_safe_metadata(doc.metadata)
                
                # Create new document with embedding
                updated_doc = Document(
                    page_content=doc.page_content,
                    metadata={
                        **safe_metadata,
                        "embedding": embedding
                    }
                )
                processed_docs.append(updated_doc)
        
        logger.info(f"Successfully generated embeddings for {len(processed_docs)} documents")
        return processed_docs
        
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}")
        raise


def store_in_chromadb(
    documents: List[Document],
    config: Any,
    collection_name: Optional[str] = None
) -> Chroma:
    """
    Store documents with embeddings in ChromaDB using langchain-chroma.
    
    This function implements the correct persistence logic:
    - If persist_directory and collection_name exist: append to existing collection
    - If they don't exist: create new collection and append
    
    Args:
        documents: List of documents to store.
        config: Configuration object.
        collection_name: Optional custom collection name.
        
    Returns:
        ChromaDB collection containing the stored documents.
        
    Raises:
        Exception: If there's an error during storage.
    """
    logger.info(f"Storing {len(documents)} documents in ChromaDB...")
    
    try:
        # Create embeddings client
        embeddings_client = create_embeddings_client(config)
        
        # Use provided collection name or default from config
        collection_name = collection_name or config.chroma.collection_name
        
        # Create ChromaDB client - this handles persistence automatically:
        # - If persist_directory exists: loads existing collection
        # - If persist_directory doesn't exist: creates new collection
        # - If collection_name exists: appends to existing collection
        # - If collection_name doesn't exist: creates new collection
        chroma_client = Chroma(
            persist_directory=config.chroma.persist_directory,
            embedding_function=embeddings_client,
            collection_name=collection_name
        )
        
        # Prepare documents for storage (remove embeddings from metadata)
        docs_for_storage = []
        for doc in documents:
            # Create copy without embedding in metadata
            metadata_copy = {k: v for k, v in doc.metadata.items() if k != "embedding"}
            clean_doc = Document(
                page_content=doc.page_content,
                metadata=metadata_copy
            )
            docs_for_storage.append(clean_doc)
        
        # Add documents to collection
        if docs_for_storage:
            chroma_client.add_documents(docs_for_storage)
            logger.info(f"Successfully stored {len(docs_for_storage)} documents in ChromaDB")
            logger.info(f"Collection: {collection_name}, Persist directory: {config.chroma.persist_directory}")
        else:
            logger.warning("No documents to store")
        
        return chroma_client
        
    except Exception as e:
        logger.error(f"Error storing documents in ChromaDB: {e}")
        raise


def query_chromadb(
    query_text: str,
    config: Any,
    collection_name: Optional[str] = None,
    n_results: int = 5,
    filter_metadata: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """
    Query ChromaDB for similar documents using langchain-chroma.
    
    Args:
        query_text: Text to search for.
        config: Configuration object.
        collection_name: Optional custom collection name.
        n_results: Number of results to return.
        filter_metadata: Optional metadata filter.
        
    Returns:
        List of query results with documents and metadata.
        
    Raises:
        Exception: If there's an error during querying.
    """
    try:
        # Create ChromaDB client
        chroma_client = create_chroma_client(config)
        
        # Perform similarity search
        results = chroma_client.similarity_search_with_score(
            query_text,
            k=n_results,
            filter=filter_metadata
        )
        
        # Format results
        formatted_results = []
        for doc, score in results:
            result = {
                'document': doc.page_content,
                'metadata': doc.metadata,
                'score': score
            }
            formatted_results.append(result)
        
        logger.info(f"Query returned {len(formatted_results)} results")
        return formatted_results
        
    except Exception as e:
        logger.error(f"Error querying ChromaDB: {e}")
        raise


def get_collection_stats(config: Any, collection_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Get statistics about a ChromaDB collection.
    
    Args:
        config: Configuration object.
        collection_name: Optional custom collection name.
        
    Returns:
        Dictionary containing collection statistics.
    """
    try:
        chroma_client = create_chroma_client(config)
        
        # Get collection count
        count = len(chroma_client.get()['ids']) if chroma_client.get()['ids'] else 0
        
        # Get sample of documents to analyze metadata
        sample_results = chroma_client.similarity_search_with_score(
            "sample query",
            k=min(100, count)
        ) if count > 0 else []
        
        # Analyze metadata distribution
        category_distribution = {}
        page_distribution = {}
        
        for doc, _ in sample_results:
            category = doc.metadata.get('category', 'unknown')
            category_distribution[category] = category_distribution.get(category, 0) + 1
            
            page = doc.metadata.get('page_number', 'unknown')
            page_distribution[page] = page_distribution.get(page, 0) + 1
        
        stats = {
            'collection_name': collection_name or config.chroma.collection_name,
            'total_documents': count,
            'category_distribution': category_distribution,
            'page_distribution': page_distribution
        }
        
        logger.info(f"Collection stats: {count} documents")
        return stats
        
    except Exception as e:
        logger.error(f"Error getting collection stats: {e}")
        raise


def count_tokens(text: str, model: str = "text-embedding-3-small") -> int:
    """
    Count tokens in text using tiktoken.
    
    Args:
        text: Text to count tokens for
        model: Model name for tokenizer
        
    Returns:
        Number of tokens
    """
    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except Exception as e:
        logger.warning(f"Could not count tokens for {model}, using character estimate: {e}")
        # Fallback: rough estimate (1 token ≈ 4 characters)
        return len(text) // 4

def batch_documents_by_tokens(
    documents: List[Dict[str, Any]], 
    max_tokens_per_batch: int = 300000,
    model: str = "text-embedding-3-small"
) -> List[List[Dict[str, Any]]]:
    """
    Split documents into batches based on token limits.
    
    Args:
        documents: List of documents to batch
        max_tokens_per_batch: Maximum tokens per batch
        model: Embedding model name
        
    Returns:
        List of document batches
    """
    batches = []
    current_batch = []
    current_tokens = 0
    
    for doc in documents:
        # Count tokens for this document
        content = doc.get('content', '')
        doc_tokens = count_tokens(content, model)
        
        # Check if adding this document would exceed the limit
        if current_tokens + doc_tokens > max_tokens_per_batch and current_batch:
            # Start a new batch
            batches.append(current_batch)
            current_batch = [doc]
            current_tokens = doc_tokens
        else:
            # Add to current batch
            current_batch.append(doc)
            current_tokens += doc_tokens
    
    # Add the last batch
    if current_batch:
        batches.append(current_batch)
    
    logger.info(f"Split {len(documents)} documents into {len(batches)} batches")
    for i, batch in enumerate(batches):
        batch_tokens = sum(count_tokens(doc.get('content', ''), model) for doc in batch)
        logger.info(f"Batch {i+1}: {len(batch)} documents, ~{batch_tokens:,} tokens")
    
    return batches

def generate_embeddings_with_batching(
    documents: List[Dict[str, Any]], 
    config: Any,
    max_tokens_per_batch: int = 300000
) -> List[Dict[str, Any]]:
    """
    Generate embeddings for documents with automatic batching.
    
    Args:
        documents: List of documents
        config: Configuration object
        max_tokens_per_batch: Maximum tokens per batch
        
    Returns:
        List of documents with embeddings
    """
    if not documents:
        return []
    
    # Split documents into batches
    batches = batch_documents_by_tokens(
        documents, 
        max_tokens_per_batch, 
        config.chroma.embedding_model
    )
    
    all_documents_with_embeddings = []
    
    for i, batch in enumerate(batches):
        logger.info(f"Processing batch {i+1}/{len(batches)} ({len(batch)} documents)")
        
        try:
            # Generate embeddings for this batch
            batch_with_embeddings = generate_embeddings(batch, config)
            all_documents_with_embeddings.extend(batch_with_embeddings)
            
            logger.info(f"✅ Batch {i+1} completed successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to process batch {i+1}: {e}")
            # Continue with next batch instead of failing completely
            continue
    
    logger.info(f"🎉 Completed embedding generation for {len(all_documents_with_embeddings)} documents")
    return all_documents_with_embeddings


def check_collection_exists(config: Any) -> bool:
    """
    Check if a ChromaDB collection exists.
    
    This checks both:
    - persist_directory exists
    - collection_name exists within that directory
    
    Args:
        config: Configuration object.
        
    Returns:
        True if collection exists, False otherwise.
    """
    try:
        # First check if persist directory exists
        persist_dir = Path(config.chroma.persist_directory)
        if not persist_dir.exists():
            logger.info(f"Persist directory does not exist: {persist_dir}")
            return False
        
        # Check if the directory has any ChromaDB files
        chroma_files = list(persist_dir.glob("*.sqlite3")) + list(persist_dir.glob("chroma.sqlite3"))
        if not chroma_files:
            logger.info(f"No ChromaDB files found in persist directory: {persist_dir}")
            return False
        
        # Now check if the specific collection exists and has documents
        try:
            # Create embeddings client
            embeddings_client = create_embeddings_client(config)
            
            # Create ChromaDB client
            chroma_client = Chroma(
                persist_directory=config.chroma.persist_directory,
                embedding_function=embeddings_client,
                collection_name=config.chroma.collection_name
            )
            
            # Check if collection has documents
            collection_count = chroma_client._collection.count()
            return collection_count > 0
            
        except Exception as e:
            logger.debug(f"Error checking collection documents: {e}")
            return False
        
    except Exception as e:
        logger.debug(f"Error checking collection existence: {e}")
        return False


def get_collection_info(config: Any) -> Dict[str, Any]:
    """
    Get detailed information about the ChromaDB collection.
    
    Args:
        config: Configuration object.
        
    Returns:
        Dictionary containing detailed collection information.
    """
    try:
        # Create embeddings client
        embeddings_client = create_embeddings_client(config)
        
        # Create ChromaDB client
        chroma_client = Chroma(
            persist_directory=config.chroma.persist_directory,
            embedding_function=embeddings_client,
            collection_name=config.chroma.collection_name
        )
        
        # Get collection info
        collection = chroma_client._collection
        
        # Check persist directory status
        persist_dir = Path(config.chroma.persist_directory)
        persist_dir_exists = persist_dir.exists()
        
        # Check ChromaDB files
        chroma_files = list(persist_dir.glob("*.sqlite3")) + list(persist_dir.glob("chroma.sqlite3")) if persist_dir_exists else []
        chroma_files_exist = len(chroma_files) > 0
        
        # Get collection details
        document_count = collection.count()
        
        info = {
            "collection_name": config.chroma.collection_name,
            "persist_directory": config.chroma.persist_directory,
            "persist_directory_exists": persist_dir_exists,
            "chroma_files_exist": chroma_files_exist,
            "chroma_files_found": [str(f) for f in chroma_files],
            "document_count": document_count,
            "collection_exists": document_count > 0,
            "is_new_collection": document_count == 0,
            "metadata": collection.metadata,
            "created_at": getattr(collection, 'created_at', 'Unknown'),
            "last_updated": getattr(collection, 'last_updated', 'Unknown'),
            "status": "ready" if document_count > 0 else "empty" if chroma_files_exist else "not_initialized"
        }
        
        logger.info(f"Collection info: {info}")
        return info
        
    except Exception as e:
        logger.error(f"Error getting collection info: {e}")
        raise
