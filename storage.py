"""
Storage module for the Multimodal RAG Pipeline.

This module handles saving and loading processed documents to/from JSON files,
with proper metadata handling and ChromaDB compatibility.
"""

import json
import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime
from langchain.schema import Document

from utils import create_safe_metadata

logger = logging.getLogger(__name__)


def save_to_json(
    documents: List[Any],
    output_path: str,
    include_metadata: bool = True
) -> str:
    """
    Save documents to a JSON file with proper serialization.
    
    Args:
        documents: List of documents to save (Document objects or dictionaries).
        output_path: Path where to save the JSON file.
        include_metadata: Whether to include document metadata.
        
    Returns:
        Path to the saved JSON file.
        
    Raises:
        Exception: If there's an error during saving.
    """
    try:
        # Ensure output directory exists
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert documents to dictionaries if they're Document objects
        converted_docs = convert_documents_to_dicts(documents)
        
        # Save to JSON file
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(converted_docs, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved {len(converted_docs)} documents to: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"Error saving documents to JSON: {e}")
        raise


def load_from_json(
    json_path: str,
    include_metadata: bool = True
) -> List[Document]:
    """
    Load documents from a JSON file.
    
    Args:
        json_path: Path to the JSON file to load.
        include_metadata: Whether to expect metadata in the JSON.
        
    Returns:
        List of loaded documents.
        
    Raises:
        FileNotFoundError: If the JSON file doesn't exist.
        Exception: If there's an error during loading.
    """
    try:
        if not Path(json_path).exists():
            raise FileNotFoundError(f"JSON file not found: {json_path}")
        
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        documents = []
        
        for item in data:
            if not isinstance(item, dict):
                logger.warning(f"Skipping invalid document item: {type(item)}")
                continue
            
            page_content = item.get("page_content", "")
            metadata = item.get("metadata", {}) if include_metadata else {}
            
            doc = Document(page_content=page_content, metadata=metadata)
            documents.append(doc)
        
        logger.info(f"Loaded {len(documents)} documents from: {json_path}")
        return documents
        
    except Exception as e:
        logger.error(f"Error loading documents from JSON: {e}")
        raise


def save_processing_summary(
    documents: List[Any],
    output_path: str,
    config: Any
) -> str:
    """
    Save a summary of processing results to a JSON file.
    
    Args:
        documents: List of processed documents (Document objects or dictionaries).
        output_path: Path where to save the summary.
        config: Configuration object used for processing.
        
    Returns:
        Path to the saved summary file.
    """
    try:
        # Convert documents to dictionaries if they're Document objects
        converted_docs = convert_documents_to_dicts(documents)
        
        # Categorize documents
        categories = {
            'tables': [],
            'images': [],
            'text': []
        }
        
        for doc in converted_docs:
            category = doc.get('category', '').strip()
            
            if category == 'Table':
                categories['tables'].append(doc)
            elif category == 'Image':
                categories['images'].append(doc)
            else:
                categories['text'].append(doc)
        
        # Create summary
        summary = {
            "processing_config": {
                "pdf_path": config.pdf_path,
                "extract_mode": config.extract_mode,
                "output_dir": config.output_dir
            },
            "document_counts": {
                "total": len(converted_docs),
                "tables": len(categories['tables']),
                "images": len(categories['images']),
                "text_chunks": len(categories['text'])
            },
            "processing_stats": {
                "processed_tables": sum(1 for doc in categories['tables'] if doc.get('processed', False)),
                "processed_images": sum(1 for doc in categories['images'] if doc.get('summary_generated', False)),
                "tables_with_markdown": sum(1 for doc in categories['tables'] if 'table_image_path' in doc),
                "images_with_summaries": sum(1 for doc in categories['images'] if doc.get('summary_generated', False))
            }
        }
        
        # Save summary
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved processing summary to: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"Error saving processing summary: {e}")
        raise


def validate_document_structure(documents: List[Document]) -> Dict[str, Any]:
    """
    Validate the structure of documents and return validation results.
    
    Args:
        documents: List of documents to validate.
        
    Returns:
        Dictionary containing validation results and statistics.
    """
    validation_results = {
        "total_documents": len(documents),
        "valid_documents": 0,
        "invalid_documents": 0,
        "missing_content": 0,
        "missing_metadata": 0,
        "category_distribution": {},
        "errors": []
    }
    
    for i, doc in enumerate(documents):
        is_valid = True
        errors = []
        
        # Check page content
        if not doc.page_content or not doc.page_content.strip():
            validation_results["missing_content"] += 1
            is_valid = False
            errors.append("Missing or empty page content")
        
        # Check metadata
        if not doc.metadata:
            validation_results["missing_metadata"] += 1
            is_valid = False
            errors.append("Missing metadata")
        
        # Check category distribution
        category = doc.metadata.get('category', 'unknown') if doc.metadata else 'unknown'
        validation_results["category_distribution"][category] = validation_results["category_distribution"].get(category, 0) + 1
        
        if is_valid:
            validation_results["valid_documents"] += 1
        else:
            validation_results["invalid_documents"] += 1
            validation_results["errors"].append({
                "document_index": i,
                "errors": errors
            })
    
    logger.info(f"Document validation complete: {validation_results['valid_documents']} valid, "
                f"{validation_results['invalid_documents']} invalid")
    
    return validation_results

def convert_documents_to_dicts(documents: List[Any]) -> List[Dict[str, Any]]:
    """
    Convert LangChain Document objects to dictionaries for JSON serialization.
    
    Args:
        documents: List of Document objects or dictionaries
        
    Returns:
        List of dictionaries in LangChain Document format
    """
    converted_docs = []
    
    for doc in documents:
        if hasattr(doc, 'page_content') and hasattr(doc, 'metadata'):
            # LangChain Document object - convert to standard format
            converted_doc = {
                'page_content': doc.page_content,
                'metadata': doc.metadata
            }
        elif isinstance(doc, dict):
            # Already a dictionary - ensure it's in LangChain format
            if 'page_content' in doc:
                # Already in LangChain format
                converted_doc = doc
            elif 'content' in doc:
                # Convert from old format to LangChain format
                converted_doc = {
                    'page_content': doc['content'],
                    'metadata': doc.get('metadata', {})
                }
            else:
                # Unknown format, try to convert
                converted_doc = {
                    'page_content': str(doc.get('content', doc.get('page_content', ''))),
                    'metadata': doc.get('metadata', {})
                }
        else:
            # Unknown type, create basic structure
            converted_doc = {
                'page_content': str(doc),
                'metadata': {}
            }
        
        converted_docs.append(converted_doc)
    
    return converted_docs


def save_pdf_results_separately(
    documents: List[Any], 
    pdf_path: str, 
    output_dir: str,
    separator: str = "===PDF_SEPARATOR==="
) -> str:
    """
    Save processed documents for a single PDF with separator.
    
    Args:
        documents: List of processed documents
        pdf_path: Path to the source PDF
        output_dir: Output directory
        separator: Separator string to mark PDF boundaries
        
    Returns:
        Path to the saved file
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate filename based on PDF name
    pdf_name = Path(pdf_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{pdf_name}_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)
    
    # Convert documents to dictionaries for JSON serialization
    converted_documents = convert_documents_to_dicts(documents)
    
    # Prepare data with separator
    data = {
        "pdf_path": pdf_path,
        "processed_at": timestamp,
        "document_count": len(converted_documents),
        "separator": separator,
        "documents": converted_documents  # Now in LangChain Document format
    }
    
    # Save to file
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Saved {len(documents)} documents for {pdf_name} to {filepath}")
    return filepath

def load_pdf_results_separately(filepath: str) -> Dict[str, Any]:
    """
    Load processed documents for a single PDF.
    
    Args:
        filepath: Path to the JSON file
        
    Returns:
        Dictionary containing PDF data and documents
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        logger.info(f"Loaded {data['document_count']} documents from {filepath}")
        return data
        
    except Exception as e:
        logger.error(f"Error loading {filepath}: {e}")
        raise

def get_all_pdf_result_files(output_dir: str) -> List[str]:
    """
    Get all PDF result files in the output directory.
    
    Args:
        output_dir: Output directory to search
        
    Returns:
        List of file paths
    """
    if not os.path.exists(output_dir):
        return []
    
    pdf_files = []
    for file in os.listdir(output_dir):
        if file.endswith('.json') and '_' in file:  # PDF result files
            filepath = os.path.join(output_dir, file)
            pdf_files.append(filepath)
    
    # Sort by timestamp (newest first)
    pdf_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    
    logger.info(f"Found {len(pdf_files)} PDF result files in {output_dir}")
    return pdf_files


def combine_pdf_results_with_separators(pdf_files: List[str], separator: str = "===PDF_SEPARATOR===") -> List[Dict[str, Any]]:
    """
    Combine multiple PDF results into a single list with separators.
    
    Args:
        pdf_files: List of PDF result file paths
        separator: Separator string to insert between PDFs
        
    Returns:
        Combined list of documents with separators
    """
    combined_documents = []
    
    for i, pdf_file in enumerate(pdf_files):
        # Load PDF results
        pdf_data = load_pdf_results_separately(pdf_file)
        documents = pdf_data.get('documents', [])
        
        # Add separator before each PDF (except the first)
        if i > 0:
            separator_doc = {
                "content": separator,
                "source": "separator",
                "page": 0,
                "category": "separator",
                "title": f"PDF_SEPARATOR_{i}",
                "chunk_id": f"separator_{i}",
                "pdf_path": "combined",
                "extraction_date": datetime.now().isoformat(),
                "content_type": "separator",
                "confidence": 1.0
            }
            combined_documents.append(separator_doc)
        
        # Add documents from this PDF
        combined_documents.extend(documents)
        
        logger.info(f"Added {len(documents)} documents from {Path(pdf_file).stem}")
    
    logger.info(f"Combined {len(combined_documents)} total documents from {len(pdf_files)} PDFs")
    return combined_documents

def batch_pdf_results_for_embedding(
    pdf_files: List[str], 
    max_tokens_per_batch: int = 300000,
    model: str = "text-embedding-3-small"
) -> List[List[Dict[str, Any]]]:
    """
    Batch PDF results for embedding based on token limits.
    
    Args:
        pdf_files: List of PDF result file paths
        max_tokens_per_batch: Maximum tokens per batch
        model: Embedding model name
        
    Returns:
        List of document batches
    """
    from embeddings import count_tokens
    
    batches = []
    current_batch = []
    current_tokens = 0
    current_pdfs = []
    
    for pdf_file in pdf_files:
        try:
            # Load PDF results
            pdf_data = load_pdf_results_separately(pdf_file)
            documents = pdf_data['documents']
            pdf_name = Path(pdf_data['pdf_path']).stem
            
            # Calculate tokens for this PDF
            pdf_tokens = sum(count_tokens(doc.get('content', ''), model) for doc in documents)
            
            logger.info(f"PDF {pdf_name}: {len(documents)} docs, ~{pdf_tokens:,} tokens")
            
            # Check if adding this PDF would exceed the limit
            if current_tokens + pdf_tokens > max_tokens_per_batch and current_batch:
                # Start a new batch
                batches.append({
                    'documents': current_batch,
                    'pdfs': current_pdfs,
                    'total_tokens': current_tokens
                })
                current_batch = documents
                current_pdfs = [pdf_name]
                current_tokens = pdf_tokens
            else:
                # Add to current batch
                current_batch.extend(documents)
                current_pdfs.append(pdf_name)
                current_tokens += pdf_tokens
                
        except Exception as e:
            logger.error(f"Error processing {pdf_file}: {e}")
            continue
    
    # Add the last batch
    if current_batch:
        batches.append({
            'documents': current_batch,
            'pdfs': current_pdfs,
            'total_tokens': current_tokens
        })
    
    logger.info(f"Created {len(batches)} batches for embedding")
    for i, batch in enumerate(batches):
        logger.info(f"Batch {i+1}: {len(batch['pdfs'])} PDFs, {len(batch['documents'])} docs, ~{batch['total_tokens']:,} tokens")
        logger.info(f"  PDFs: {', '.join(batch['pdfs'])}")
    
    return batches

def save_embedding_batch_results(
    batch_results: List[Dict[str, Any]], 
    output_dir: str,
    batch_prefix: str = "embedding_batch"
) -> List[str]:
    """
    Save embedding batch results separately.
    
    Args:
        batch_results: List of batch results with embeddings
        output_dir: Output directory
        batch_prefix: Prefix for batch files
        
    Returns:
        List of saved file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    
    saved_files = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for i, batch in enumerate(batch_results):
        filename = f"{batch_prefix}_{i+1}_{timestamp}.json"
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(batch, f, indent=2, ensure_ascii=False)
        
        saved_files.append(filepath)
        logger.info(f"Saved embedding batch {i+1} to {filepath}")
    
    return saved_files
