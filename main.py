"""
Main module for the Multimodal RAG Pipeline.

This module provides the main entry point and orchestration functions for
the complete pipeline, including different extraction modes and processing workflows.
"""

import logging
import sys
import os
import time
from typing import List, Optional, Dict, Any
from pathlib import Path
from colorama import init, Fore, Back, Style

# Initialize colorama for cross-platform colored output
init(autoreset=True)

# Custom colored formatter for key log messages
class ColoredFormatter(logging.Formatter):
    """Custom formatter that adds colors only to key log messages."""
    
    def format(self, record):
        # Get the original formatted message
        formatted = super().format(record)
        
        # Add colors only to key messages
        if "Pipeline completed successfully" in record.getMessage():
            return f"{Fore.GREEN}{formatted}{Style.RESET_ALL}"
        elif "ERROR" in record.getMessage() or "Failed" in record.getMessage():
            return f"{Fore.RED}{formatted}{Style.RESET_ALL}"
        elif "WARNING" in record.getMessage():
            return f"{Fore.YELLOW}{formatted}{Style.RESET_ALL}"
        elif "Step " in record.getMessage() and ":" in record.getMessage():
            return f"{Fore.CYAN}{formatted}{Style.RESET_ALL}"
        elif "Extracted " in record.getMessage() and " documents" in record.getMessage():
            return f"{Fore.MAGENTA}{formatted}{Style.RESET_ALL}"
        elif "Starting Multimodal RAG Pipeline" in record.getMessage():
            return f"{Fore.BLUE}{formatted}{Style.RESET_ALL}"
        elif "=== Running pipeline with extract_mode:" in record.getMessage():
            return f"{Fore.BLUE}{Style.BRIGHT}{formatted}{Style.RESET_ALL}"
        else:
            return formatted

from config import PipelineConfig, load_config_from_yaml
from extract import extract_pdf_content, build_page_context_map, categorize_documents
from process_tables import process_tables
from process_images import process_images
from storage import save_to_json, save_processing_summary, validate_document_structure, get_all_pdf_result_files, batch_pdf_results_for_embedding, save_pdf_results_separately, combine_pdf_results_with_separators
from embeddings import generate_embeddings, store_in_chromadb, get_collection_stats, generate_embeddings_with_batching
from langchain.schema import Document

# Configure logging
# Create formatters
colored_formatter = ColoredFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
plain_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# Create handlers
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(colored_formatter)

file_handler = logging.FileHandler('multimodal_rag.log', mode='w')  # 'w' mode overwrites the file
file_handler.setFormatter(plain_formatter)  # Keep file logs plain

# Configure root logger
logging.basicConfig(
    level=logging.INFO,
    handlers=[console_handler, file_handler]
)

logger = logging.getLogger(__name__)


def format_time(seconds: float) -> str:
    """Format time in a human-readable way."""
    if seconds < 60:
        return f"{seconds:.2f} seconds"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.1f}s"
    else:
        hours = int(seconds // 3600)
        remaining_minutes = int((seconds % 3600) // 60)
        remaining_seconds = seconds % 60
        return f"{hours}h {remaining_minutes}m {remaining_seconds:.1f}s"


def run_pipeline(config: PipelineConfig) -> List[dict]:
    """
    Run the complete Multimodal RAG Pipeline.
    
    Args:
        config: Configuration object for the pipeline.
        
    Returns:
        List of processed documents.
        
    Raises:
        Exception: If there's an error during pipeline execution.
    """
    pipeline_start_time = time.time()
    logger.info("Starting Multimodal RAG Pipeline...")
    logger.info(f"Configuration loaded - extract_mode: {config.extract_mode}")
    
    # Get all PDF paths to process
    pdf_paths = config.get_pdf_paths()
    
    if not pdf_paths:
        logger.error("No PDF files found to process")
        return []
    
    logger.info(f"📄 Found {len(pdf_paths)} PDF(s) to process")
    
    # Process each PDF
    all_documents = []
    pdf_results_dir = os.path.join(config.output_dir, "pdf_results")
    
    for i, pdf_path in enumerate(pdf_paths, 1):
        pdf_start_time = time.time()
        logger.info(f"🔄 Processing PDF {i}/{len(pdf_paths)}: {pdf_path}")
        
        logger.info(f"Step 1: Extracting content from PDF: {pdf_path}")
        step_start_time = time.time()
        extracted_content = extract_pdf_content(pdf_path, config)
        step_time = time.time() - step_start_time
        logger.info(f"✅ Step 1 completed in {format_time(step_time)}")
        
        logger.info(f"Step 2: Building page context map")
        step_start_time = time.time()
        page_context_map = build_page_context_map(extracted_content)
        step_time = time.time() - step_start_time
        logger.info(f"✅ Step 2 completed in {format_time(step_time)}")
        
        logger.info(f"Step 3: Categorizing documents")
        step_start_time = time.time()
        categorized_docs = categorize_documents(extracted_content)
        step_time = time.time() - step_start_time
        logger.info(f"✅ Step 3 completed in {format_time(step_time)}")
        
        # Initialize processed documents with categorized docs
        processed_docs = []
        
        # Step 4: Process tables (only if extract_mode allows it)
        if config.extract_mode in ["tables_only", "all", "text_and_tables"]:
            logger.info(f"Step 4: Processing tables")
            step_start_time = time.time()
            table_docs = categorized_docs.get('tables', [])
            if table_docs:
                processed_tables = process_tables(table_docs, page_context_map, config)
                processed_docs.extend(processed_tables)
                step_time = time.time() - step_start_time
                logger.info(f"✅ Step 4 completed in {step_time:.2f} seconds - processed {len(processed_tables)} tables")
            else:
                logger.info("No tables found to process")
                step_time = time.time() - step_start_time
                logger.info(f"✅ Step 4 completed in {step_time:.2f} seconds - no tables found")
        else:
            logger.info(f"Step 4: Skipping tables (extract_mode: {config.extract_mode})")
        
        # Step 5: Process images (only if extract_mode allows it)
        if config.extract_mode in ["images_only", "all"]:
            logger.info(f"Step 5: Processing images")
            step_start_time = time.time()
            image_docs = categorized_docs.get('images', [])
            if image_docs:
                processed_images = process_images(image_docs, config)
                processed_docs.extend(processed_images)
                step_time = time.time() - step_start_time
                logger.info(f"✅ Step 5 completed in {step_time:.2f} seconds - processed {len(processed_images)} images")
            else:
                logger.info("No images found to process")
                step_time = time.time() - step_start_time
                logger.info(f"✅ Step 5 completed in {step_time:.2f} seconds - no images found")
        else:
            logger.info(f"Step 5: Skipping images (extract_mode: {config.extract_mode})")
        
        # Step 6: Add text documents (only if extract_mode allows it)
        if config.extract_mode in ["text_only", "all", "text_and_tables"]:
            logger.info(f"Step 6: Adding text documents")
            step_start_time = time.time()
            text_docs = categorized_docs.get('text', [])
            processed_docs.extend(text_docs)
            step_time = time.time() - step_start_time
            logger.info(f"✅ Step 6 completed in {step_time:.2f} seconds - added {len(text_docs)} text documents")
        else:
            logger.info(f"Step 6: Skipping text (extract_mode: {config.extract_mode})")
        
        # Step 7: Save PDF results separately
        logger.info(f"Step 7: Saving PDF results separately")
        step_start_time = time.time()
        saved_file = save_pdf_results_separately(
            processed_docs, 
            pdf_path, 
            pdf_results_dir,
            config.pipeline.page_separator
        )
        step_time = time.time() - step_start_time
        logger.info(f"✅ Step 7 completed in {step_time:.2f} seconds")
        
        # Step 8: Finalizing documents
        logger.info(f"Step 8: Finalizing documents")
        step_start_time = time.time()
        final_documents = finalize_documents(processed_docs, config)
        step_time = time.time() - step_start_time
        logger.info(f"✅ Step 8 completed in {step_time:.2f} seconds")
        
        all_documents.extend(final_documents)
        
        # Calculate total time for this PDF
        pdf_total_time = time.time() - pdf_start_time
        logger.info(f"✅ Completed processing {pdf_path}: {len(final_documents)} documents in {format_time(pdf_total_time)}")
    
    # Step 9: Save combined results
    logger.info(f"Step 9: Saving combined results")
    step_start_time = time.time()
    save_to_json(all_documents, config.output_json)
    step_time = time.time() - step_start_time
    logger.info(f"✅ Step 9 completed in {step_time:.2f} seconds")
    
    # Step 10: Optional ChromaDB ingestion
    if config.pipeline.chroma_ingestion:
        logger.info(f"Step 10: ChromaDB ingestion enabled - processing all documents")
        step_start_time = time.time()
        process_chroma_ingestion(all_documents, config)
        step_time = time.time() - step_start_time
        logger.info(f"✅ Step 10 completed in {step_time:.2f} seconds")
    
    # Calculate total pipeline time
    pipeline_total_time = time.time() - pipeline_start_time
    logger.info(f"🎉 Pipeline completed successfully. Processed {len(all_documents)} documents in {format_time(pipeline_total_time)} total.")
    return all_documents


def finalize_documents(documents: List[Any], config: PipelineConfig) -> List[dict]:
    """
    Finalize documents for storage.
    
    Args:
        documents: List of documents to finalize (Document objects or dicts)
        config: Configuration object
        
    Returns:
        List of finalized documents as dictionaries
    """
    # Convert documents to dictionaries if they're Document objects
    from storage import convert_documents_to_dicts
    dict_documents = convert_documents_to_dicts(documents)
    
    # Save processing summary
    summary_path = config.output_json.replace('.json', '_summary.json')
    save_processing_summary(documents, summary_path, config)
    
    return dict_documents


def process_chroma_ingestion(documents: List[dict], config: PipelineConfig) -> None:
    """
    Simple ChromaDB ingestion: Convert to LangChain Documents and ingest.
    
    Args:
        documents: List of processed documents (as dictionaries)
        config: Configuration object
        
    Returns:
        None
    """
    ingestion_start_time = time.time()
    logger.info("Processing ChromaDB ingestion...")
    
    # Convert to LangChain Document format
    conversion_start_time = time.time()
    langchain_docs = []
    for doc in documents:
        # Handle both old format (content) and new format (page_content)
        page_content = doc.get('page_content', doc.get('content', ''))
        metadata = doc.get('metadata', {})
        
        langchain_doc = Document(
            page_content=page_content,
            metadata=metadata
        )
        langchain_docs.append(langchain_doc)
    
    conversion_time = time.time() - conversion_start_time
    logger.info(f"Converted {len(langchain_docs)} documents to LangChain format in {conversion_time:.2f} seconds")
    
    # Generate embeddings and store in ChromaDB
    try:
        from embeddings import generate_embeddings, store_in_chromadb
        
        # Generate embeddings
        embedding_start_time = time.time()
        docs_with_embeddings = generate_embeddings(langchain_docs, config)
        embedding_time = time.time() - embedding_start_time
        logger.info(f"Generated embeddings for {len(docs_with_embeddings)} documents in {embedding_time:.2f} seconds")
        
        # Store in ChromaDB
        storage_start_time = time.time()
        collection = store_in_chromadb(docs_with_embeddings, config)
        storage_time = time.time() - storage_start_time
        logger.info(f"Stored {len(docs_with_embeddings)} documents in ChromaDB in {storage_time:.2f} seconds")
        
        # Get collection statistics
        from embeddings import get_collection_stats
        stats = get_collection_stats(config)
        logger.info(f"ChromaDB collection stats: {stats}")
        
        total_ingestion_time = time.time() - ingestion_start_time
        logger.info(f"✅ Successfully ingested {len(docs_with_embeddings)} documents into ChromaDB in {total_ingestion_time:.2f} seconds total")
        
    except Exception as e:
        logger.error(f"❌ Failed to ingest documents into ChromaDB: {e}")
        raise


def load_json_and_ingest_to_chroma(json_path: str, config: PipelineConfig) -> None:
    """
    Load documents from JSON and ingest into ChromaDB.
    
    Args:
        json_path: Path to the JSON file containing documents
        config: Configuration object
        
    Returns:
        None
    """
    logger.info(f"Loading documents from JSON: {json_path}")
    
    try:
        import json
        
        # Load documents from JSON
        with open(json_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        logger.info(f"Loaded {len(documents)} documents from JSON")
        
        # Process ChromaDB ingestion
        process_chroma_ingestion(documents, config)
        
    except FileNotFoundError:
        logger.error(f"JSON file not found: {json_path}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON format: {e}")
        raise
    except Exception as e:
        logger.error(f"Error loading JSON file: {e}")
        raise


def run_text_only_extraction(pdf_path: str, config: PipelineConfig) -> List[dict]:
    """
    Run text-only extraction pipeline.
    
    Args:
        pdf_path: Path to the PDF file or directory
        config: Configuration object
        
    Returns:
        List of text documents
    """
    logger.info("Running text-only extraction...")
    
    # Get PDF paths
    if os.path.isfile(pdf_path):
        pdf_paths = [pdf_path]
    else:
        pdf_paths = find_pdf_files(pdf_path, recursive=True)
    
    all_documents = []
    
    for pdf_file in pdf_paths:
        logger.info(f"Processing: {pdf_file}")
        
        # Extract content
        extracted_content = extract_pdf_content(pdf_file, config)
        
        # Categorize documents
        categories = categorize_documents(extracted_content)
        
        # Get only text documents
        text_docs = categories.get('text', [])
        all_documents.extend(text_docs)
        
        logger.info(f"Extracted {len(text_docs)} text documents from {pdf_file}")
    
    return all_documents


def run_tables_only_extraction(pdf_path: str, config: PipelineConfig) -> List[dict]:
    """
    Run tables-only extraction pipeline.
    
    Args:
        pdf_path: Path to the PDF file or directory
        config: Configuration object
        
    Returns:
        List of table documents
    """
    logger.info("Running tables-only extraction...")
    
    # Get PDF paths
    if os.path.isfile(pdf_path):
        pdf_paths = [pdf_path]
    else:
        pdf_paths = find_pdf_files(pdf_path, recursive=True)
    
    all_documents = []
    
    for pdf_file in pdf_paths:
        logger.info(f"Processing: {pdf_file}")
        
        # Extract content
        extracted_content = extract_pdf_content(pdf_file, config)
        
        # Build page context map
        page_context_map = build_page_context_map(extracted_content)
        
        # Categorize documents
        categories = categorize_documents(extracted_content)
        
        # Process tables
        table_docs = categories.get('tables', [])
        if table_docs:
            processed_tables = process_tables(table_docs, page_context_map, config)
            all_documents.extend(processed_tables)
        
        logger.info(f"Extracted {len(table_docs)} table documents from {pdf_file}")
    
    return all_documents


def run_images_only_extraction(pdf_path: str, config: PipelineConfig) -> List[dict]:
    """
    Run images-only extraction pipeline.
    
    Args:
        pdf_path: Path to the PDF file or directory
        config: Configuration object
        
    Returns:
        List of image documents
    """
    logger.info("Running images-only extraction...")
    
    # Get PDF paths
    if os.path.isfile(pdf_path):
        pdf_paths = [pdf_path]
    else:
        pdf_paths = find_pdf_files(pdf_path, recursive=True)
    
    all_documents = []
    
    for pdf_file in pdf_paths:
        logger.info(f"Processing: {pdf_file}")
        
        # Extract content
        extracted_content = extract_pdf_content(pdf_file, config)
        
        # Categorize documents
        categories = categorize_documents(extracted_content)
        
        # Process images
        image_docs = categories.get('images', [])
        if image_docs:
            processed_images = process_images(image_docs, config)
            all_documents.extend(processed_images)
        
        logger.info(f"Extracted {len(image_docs)} image documents from {pdf_file}")
    
    return all_documents


def run_full_extraction(pdf_path: str, config: PipelineConfig) -> List[dict]:
    """
    Run full extraction pipeline (text, tables, images).
    
    Args:
        pdf_path: Path to the PDF file or directory
        config: Configuration object
        
    Returns:
        List of all documents
    """
    logger.info("Running full extraction...")
    
    # Get PDF paths
    if os.path.isfile(pdf_path):
        pdf_paths = [pdf_path]
    else:
        pdf_paths = find_pdf_files(pdf_path, recursive=True)
    
    all_documents = []
    
    for pdf_file in pdf_paths:
        logger.info(f"Processing: {pdf_file}")
        
        # Extract content
        extracted_content = extract_pdf_content(pdf_file, config)
        
        # Build page context map
        page_context_map = build_page_context_map(extracted_content)
        
        # Categorize documents
        categories = categorize_documents(extracted_content)
        
        # Process tables
        table_docs = categories.get('tables', [])
        if table_docs:
            processed_tables = process_tables(table_docs, page_context_map, config)
            all_documents.extend(processed_tables)
        
        # Process images
        image_docs = categories.get('images', [])
        if image_docs:
            processed_images = process_images(image_docs, config)
            all_documents.extend(processed_images)
        
        # Add text documents
        text_docs = categories.get('text', [])
        all_documents.extend(text_docs)
        
        logger.info(f"Extracted {len(table_docs)} tables, {len(image_docs)} images, {len(text_docs)} text from {pdf_file}")
    
    return all_documents


def find_pdf_files(directory_path: str, recursive: bool = True) -> List[str]:
    """
    Find all PDF files in a directory.
    
    Args:
        directory_path: Path to the directory to search
        recursive: Whether to search recursively
        
    Returns:
        List of PDF file paths
    """
    pdf_paths = []
    directory = Path(directory_path)
    
    if not directory.exists():
        logger.warning(f"Directory does not exist: {directory_path}")
        return pdf_paths
    
    if recursive:
        pattern = "**/*.pdf"
    else:
        pattern = "*.pdf"
    
    for pdf_file in directory.glob(pattern):
        if pdf_file.is_file():
            pdf_paths.append(str(pdf_file))
    
    logger.info(f"Found {len(pdf_paths)} PDF files in {directory_path}")
    return pdf_paths
    """
    Run pipeline for a single PDF file.
    
    Args:
        config: Configuration object for the pipeline.
        pdf_path: Path to the PDF file to process.
        
    Returns:
        List of processed documents.
        
    Raises:
        Exception: If there's an error during pipeline execution.
    """
    logger.info(f"PDF: {pdf_path}")
    logger.info(f"Extract mode: {config.extract_mode}")
    
    try:
        # Ensure all directories exist
        config.ensure_directories()
        
        # Step 1: Extract content from PDF
        logger.info("Step 1: Extracting content from PDF...")
        all_docs = extract_pdf_content(
            pdf_path=pdf_path,
            config=config,
            extract_mode=config.extract_mode
        )
        
        if not all_docs:
            logger.warning("No documents extracted from PDF")
            return []
        
        # Step 2: Categorize documents
        logger.info("Step 2: Categorizing documents...")
        categories = categorize_documents(all_docs)
        
        # Step 3: Build page context map for table processing
        logger.info("Step 3: Building page context map...")
        page_context_map = build_page_context_map(all_docs)
        
        # Step 4: Process tables (if any)
        processed_docs = []
        if categories['tables'] and config.extract_mode in ["tables_only", "all"]:
            logger.info("Step 4: Processing tables...")
            processed_tables = process_tables(
                table_documents=categories['tables'],
                page_context_map=page_context_map,
                config=config
            )
            processed_docs.extend(processed_tables)
        
        # Step 5: Process images (if any)
        if categories['images'] and config.extract_mode in ["images_only", "all"]:
            logger.info("Step 5: Processing images...")
            processed_images = process_images(
                image_documents=categories['images'],
                config=config
            )
            processed_docs.extend(processed_images)
        
        # Step 6: Add text documents (if any)
        if categories['text'] and config.extract_mode in ["text_only", "all"]:
            logger.info("Step 6: Adding text documents...")
            processed_docs.extend(categories['text'])
        
        # Step 7: Validate document structure
        logger.info("Step 7: Validating document structure...")
        validation_results = validate_document_structure(processed_docs)
        logger.info(f"Validation results: {validation_results['valid_documents']} valid, "
                   f"{validation_results['invalid_documents']} invalid")
        
        # Step 8: Save to JSON (separately for each PDF)
        logger.info("Step 8: Saving to JSON...")
        pdf_results_dir = os.path.join(config.output_dir, "pdf_results")
        saved_file = save_pdf_results_separately(processed_docs, pdf_path, pdf_results_dir)
        
        # Also save combined results for backward compatibility
        save_to_json(processed_docs, config.output_json)
        
        # Step 9: Save processing summary
        summary_path = config.output_json.replace('.json', '_summary.json')
        save_processing_summary(processed_docs, summary_path, config)
        
        logger.info(f"Pipeline completed successfully. Processed {len(processed_docs)} documents.")
        return processed_docs
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise



        config.extract_mode = "text_only"
    
    logger.info("Running text-only extraction...")
    return run_pipeline(config)


def run_tables_only_extraction(pdf_path: str, config: Optional[PipelineConfig] = None) -> List[dict]:
    """
    Extract and process only tables from PDF.
    
    Args:
        pdf_path: Path to the PDF file.
        config: Optional configuration object. If not provided, creates default config.
        
    Returns:
        List of processed table documents.
    """
    if config is None:
        config = PipelineConfig(pdf_path=pdf_path, extract_mode="tables_only")
    else:
        config.pdf_path = pdf_path
        config.extract_mode = "tables_only"
    
    logger.info("Running tables-only extraction...")
    return run_pipeline(config)


def run_images_only_extraction(pdf_path: str, config: Optional[PipelineConfig] = None) -> List[dict]:
    """
    Extract and process only images from PDF.
    
    Args:
        pdf_path: Path to the PDF file.
        config: Optional configuration object. If not provided, creates default config.
        
    Returns:
        List of processed image documents.
    """
    if config is None:
        config = PipelineConfig(pdf_path=pdf_path, extract_mode="images_only")
    else:
        config.pdf_path = pdf_path
        config.extract_mode = "images_only"
    
    logger.info("Running images-only extraction...")
    return run_pipeline(config)


def run_full_extraction(pdf_path: str, config: Optional[PipelineConfig] = None) -> List[dict]:
    """
    Extract and process all content (text, tables, images) from PDF.
    
    Args:
        pdf_path: Path to the PDF file.
        config: Optional configuration object. If not provided, creates default config.
        
    Returns:
        List of all processed documents.
    """
    if config is None:
        config = PipelineConfig(pdf_path=pdf_path, extract_mode="all")
    else:
        config.pdf_path = pdf_path
        # Don't override extract_mode from config
    
    logger.info("Running full extraction...")
    return run_pipeline(config)


def run_with_embeddings(config: PipelineConfig) -> None:
    """
    Run the complete pipeline including embedding generation and ChromaDB storage.
    
    Args:
        config: Configuration object for the pipeline.
        
    Returns:
        None
    """
    logger.info("Running pipeline with embeddings...")
    
    # Run the main pipeline
    documents = run_pipeline(config)
    
    if not documents:
        logger.warning("No documents to process for embeddings")
        return
    
    # Generate embeddings with automatic batching for large document sets
    logger.info("Generating embeddings...")
    if config.chroma.enable_batch_processing and len(documents) > 100:  # Use batching for large document sets
        logger.info(f"Large document set detected ({len(documents)} docs), using batch processing...")
        documents_with_embeddings = generate_embeddings_with_batching(
            documents, 
            config, 
            max_tokens_per_batch=config.chroma.max_tokens_per_batch
        )
    else:
        documents_with_embeddings = generate_embeddings(documents, config)
    
    # Store in ChromaDB
    logger.info("Storing in ChromaDB...")
    collection = store_in_chromadb(documents_with_embeddings, config)
    
    # Get collection statistics
    stats = get_collection_stats(config)
    logger.info(f"ChromaDB collection stats: {stats}")
    
    logger.info("Pipeline with embeddings completed successfully!")


def run_embeddings_from_separate_pdfs(config: PipelineConfig) -> None:
    """
    Generate embeddings from separately saved PDF results.
    
    Args:
        config: Configuration object for the pipeline.
        
    Returns:
        None
    """
    logger.info("Running embeddings from separate PDF results...")
    
    # Get all PDF result files
    pdf_results_dir = os.path.join(config.output_dir, "pdf_results")
    pdf_files = get_all_pdf_result_files(pdf_results_dir)
    
    if not pdf_files:
        logger.warning("No PDF result files found. Run the main pipeline first.")
        return
    
    # Batch PDF results for embedding
    logger.info("Batching PDF results for embedding...")
    batches = batch_pdf_results_for_embedding(
        pdf_files, 
        max_tokens_per_batch=config.chroma.max_tokens_per_batch,
        model=config.chroma.embedding_model
    )
    
    if not batches:
        logger.warning("No batches created for embedding")
        return
    
    # Process each batch
    all_documents_with_embeddings = []
    
    for i, batch in enumerate(batches):
        logger.info(f"Processing embedding batch {i+1}/{len(batches)}")
        logger.info(f"PDFs in batch: {', '.join(batch['pdfs'])}")
        
        try:
            # Generate embeddings for this batch
            batch_with_embeddings = generate_embeddings(batch['documents'], config)
            all_documents_with_embeddings.extend(batch_with_embeddings)
            
            logger.info(f"✅ Batch {i+1} completed successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to process batch {i+1}: {e}")
            continue
    
    if not all_documents_with_embeddings:
        logger.error("No documents with embeddings generated")
        return
    
    # Store in ChromaDB
    logger.info("Storing in ChromaDB...")
    collection = store_in_chromadb(all_documents_with_embeddings, config)
    
    # Get collection statistics
    stats = get_collection_stats(config)
    logger.info(f"ChromaDB collection stats: {stats}")
    
    logger.info("Embeddings from separate PDFs completed successfully!")





def main():
    """
    Main entry point for the Multimodal RAG Pipeline.
    
    This function demonstrates different usage patterns for the pipeline.
    """
    # Try to load configuration from YAML file
    config = None
    if Path("config.yaml").exists():
        try:
            logger.info("Loading configuration from config.yaml...")
            config = load_config_from_yaml("config.yaml")
            logger.info("Configuration loaded successfully from config.yaml")
        except Exception as e:
            logger.warning(f"Failed to load config.yaml: {e}")
    
    # Fallback to default configuration
    if config is None:
        logger.info("Using default configuration...")
        pdf_path = "path/to/your/document.pdf"
        
        if not Path(pdf_path).exists():
            logger.error(f"PDF file not found: {pdf_path}")
            logger.info("Please create a config.yaml file or update the pdf_path variable.")
            logger.info("Run 'python setup_config_yaml.py' to create a configuration file.")
            return
        
        config = PipelineConfig(
            pdf_path=pdf_path,
            extract_mode="text_only",  # Default to text_only for safety
            output_dir="./outputs",
            llm=PipelineConfig.LLMConfig(
                model_name="gpt-4o",
                temperature=0.0
            ),
            chroma=PipelineConfig.ChromaConfig(
                persist_directory="./chroma_db",
                collection_name="medical_docs"
            )
        )
    
    try:
        # Run the pipeline
        documents = run_pipeline(config)
        
        if documents:
            logger.info(f"Pipeline completed successfully! Processed {len(documents)} documents.")
        else:
            logger.warning("No documents were processed.")
            
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        raise


if __name__ == "__main__":
    main()
