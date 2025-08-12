#!/usr/bin/env python3
"""
Ingestion-Only Script for Multimodal RAG Pipeline

This script is for when you have already extracted documents from PDFs
and saved them separately. It only handles:
1. Loading existing extracted documents
2. Generating embeddings
3. Storing in ChromaDB

NO extraction or preprocessing is performed.

Usage:
    python ingest_only.py
"""

import logging
import sys
from pathlib import Path
from typing import List, Dict, Any

from config import load_config_from_yaml
from embeddings import generate_embeddings_with_batching, store_in_chromadb, get_collection_info
from storage import get_all_pdf_result_files, batch_pdf_results_for_embedding

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def ingest_from_separate_pdfs(config) -> bool:
    """
    Ingest documents from separately saved PDF result files.
    
    Args:
        config: Pipeline configuration
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Step 1: Check if PDF result files exist
        pdf_results_dir = "outputs/pdf_results"
        if not Path(pdf_results_dir).exists():
            logger.error(f"PDF results directory not found: {pdf_results_dir}")
            logger.info("Please run extraction first to create PDF result files.")
            return False
        
        # Step 2: Get all PDF result files
        pdf_files = get_all_pdf_result_files(pdf_results_dir)
        if not pdf_files:
            logger.error(f"No PDF result files found in {pdf_results_dir}")
            logger.info("Please run extraction first to create PDF result files.")
            return False
        
        logger.info(f"Found {len(pdf_files)} PDF result files for ingestion")
        
        # Step 3: Batch PDF results for embedding
        logger.info("=== Batching PDF Results for Embedding ===")
        batches = batch_pdf_results_for_embedding(
            pdf_files=pdf_files,
            max_tokens_per_batch=config.chroma.max_tokens_per_batch,
            model=config.chroma.embedding_model
        )
        
        logger.info(f"Created {len(batches)} batches for embedding")
        
        # Step 4: Process each batch
        total_documents_processed = 0
        total_embeddings_generated = 0
        
        for batch_idx, batch in enumerate(batches, 1):
            logger.info(f"=== Processing Batch {batch_idx}/{len(batches)} ===")
            logger.info(f"Batch contains {len(batch['documents'])} documents")
            logger.info(f"Estimated tokens: {batch['total_tokens']:,}")
            
            # Generate embeddings for this batch
            documents_with_embeddings = generate_embeddings_with_batching(
                documents=batch['documents'],
                config=config,
                max_tokens_per_batch=config.chroma.max_tokens_per_batch
            )
            
            # Store in ChromaDB
            collection = store_in_chromadb(documents_with_embeddings, config)
            
            total_documents_processed += len(batch['documents'])
            total_embeddings_generated += len(documents_with_embeddings)
            
            logger.info(f"✅ Batch {batch_idx} completed: {len(documents_with_embeddings)} embeddings stored")
        
        # Step 5: Final summary
        logger.info("=== Ingestion Summary ===")
        logger.info(f"Total PDF files processed: {len(pdf_files)}")
        logger.info(f"Total documents ingested: {total_documents_processed}")
        logger.info(f"Total embeddings generated: {total_embeddings_generated}")
        logger.info(f"Total batches processed: {len(batches)}")
        
        # Get final collection stats
        collection_info = get_collection_info(config)
        logger.info(f"ChromaDB collection status: {collection_info['status']}")
        logger.info(f"Total documents in collection: {collection_info['document_count']}")
        
        return True
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        return False


def ingest_from_combined_json(config) -> bool:
    """
    Ingest documents from the combined preprocessed_docs.json file.
    
    Args:
        config: Pipeline configuration
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Step 1: Check if combined JSON exists
        json_path = config.output_json
        if not Path(json_path).exists():
            logger.error(f"Combined JSON file not found: {json_path}")
            logger.info("Please run extraction first to create the combined JSON file.")
            return False
        
        logger.info(f"Loading documents from: {json_path}")
        
        # Step 2: Load documents from JSON
        from embeddings_from_json import load_documents_from_json
        documents = load_documents_from_json(json_path)
        
        if not documents:
            logger.warning("No documents found in JSON file")
            return False
        
        logger.info(f"Loaded {len(documents)} documents for ingestion")
        
        # Step 3: Generate embeddings
        logger.info("=== Generating Embeddings ===")
        if config.chroma.enable_batch_processing and len(documents) > 100:
            logger.info(f"Large document set detected ({len(documents)} docs), using batch processing...")
            documents_with_embeddings = generate_embeddings_with_batching(
                documents, 
                config, 
                max_tokens_per_batch=config.chroma.max_tokens_per_batch
            )
        else:
            from embeddings import generate_embeddings
            documents_with_embeddings = generate_embeddings(documents, config)
        
        # Step 4: Store in ChromaDB
        logger.info("=== Storing in ChromaDB ===")
        collection = store_in_chromadb(documents_with_embeddings, config)
        
        # Step 5: Get collection statistics
        collection_info = get_collection_info(config)
        logger.info(f"✅ Ingestion completed successfully!")
        logger.info(f"Documents processed: {len(documents)}")
        logger.info(f"Embeddings generated: {len(documents_with_embeddings)}")
        logger.info(f"ChromaDB collection status: {collection_info['status']}")
        logger.info(f"Total documents in collection: {collection_info['document_count']}")
        
        return True
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        return False


def main():
    """
    Main function for ingestion-only processing.
    """
    logger.info("🚀 Starting Ingestion-Only Pipeline")
    logger.info("This script will NOT perform any extraction or preprocessing")
    logger.info("It will only load existing documents and generate embeddings")
    
    # Load configuration
    config = None
    if Path("config.yaml").exists():
        try:
            logger.info("Loading configuration from config.yaml...")
            config = load_config_from_yaml("config.yaml")
            logger.info("Configuration loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load config.yaml: {e}")
            return
    else:
        logger.error("config.yaml not found. Please create a configuration file first.")
        return
    
    try:
        # Check which ingestion method to use
        pdf_results_dir = Path("outputs/pdf_results")
        combined_json_path = Path(config.output_json)
        
        if pdf_results_dir.exists() and list(pdf_results_dir.glob("*.json")):
            logger.info("Found separate PDF result files - using separate processing ingestion")
            success = ingest_from_separate_pdfs(config)
        elif combined_json_path.exists():
            logger.info("Found combined JSON file - using combined ingestion")
            success = ingest_from_combined_json(config)
        else:
            logger.error("No existing extracted documents found!")
            logger.info("Please run extraction first to create either:")
            logger.info("  - Separate PDF result files in outputs/pdf_results/")
            logger.info(f"  - Combined JSON file: {config.output_json}")
            return
        
        if success:
            logger.info("🎉 Ingestion completed successfully!")
        else:
            logger.error("❌ Ingestion failed!")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Ingestion pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
