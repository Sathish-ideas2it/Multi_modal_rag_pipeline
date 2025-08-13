"""
PDF extraction module for the Multimodal RAG Pipeline.

This module handles the extraction of text, tables, and images from PDF files
using LangChain's UnstructuredPDFLoader with a dual-pass approach.
"""

import logging
from typing import List, Dict, Any, Optional
from langchain.schema import Document
from langchain_community.document_loaders import UnstructuredPDFLoader

logger = logging.getLogger(__name__)


def extract_pdf_content(
    pdf_path: str, 
    config: Any,
    extract_mode: Optional[str] = None
) -> List[Document]:
    """
    Extract text chunks, tables, and images from a PDF file using dual-pass approach.
    
    This function runs the UnstructuredPDFLoader twice due to known limitations:
    1. First pass: Extract tables and images (with table structure inference)
    2. Second pass: Extract text chunks (with chunking strategy)
    
    Args:
        pdf_path: Path to the PDF file to extract content from.
        config: Configuration object with PDF extraction settings.
        extract_mode: What to extract ("text_only", "tables_only", "images_only", "all").
        
    Returns:
        List of LangChain Document objects containing extracted content with metadata.
        
    Raises:
        FileNotFoundError: If the PDF file doesn't exist.
        Exception: If there's an error during extraction.
    """
    # Use config extract_mode if not provided
    if extract_mode is None:
        extract_mode = config.extract_mode
    
    logger.info(f"Starting PDF extraction from: {pdf_path}")
    logger.info(f"Extract mode: {extract_mode}")
    
    all_docs: List[Document] = []
    
    # First pass: Extract tables and images (if needed)
    if extract_mode in ["tables_only", "images_only", "all", "text_and_tables"]:
        # Determine what to extract based on mode
        extract_images = extract_mode in ["images_only", "all"]
        extract_tables = extract_mode in ["tables_only", "all", "text_and_tables"]
        
        if extract_images or extract_tables:
            logger.info(f"First pass: Extracting {'tables and images' if extract_images and extract_tables else 'tables' if extract_tables else 'images'}...")
            try:
                loader = UnstructuredPDFLoader(
                    file_path=pdf_path,
                    strategy=config.pdf_extraction.strategy,
                    extract_images_in_pdf=extract_images,
                    infer_table_structure=extract_tables,
                    mode='elements',
                    image_output_dir_path=config.image_processing.output_dir
                )
                first_pass_data = loader.load()
                
                # Filter based on extract mode
                if extract_mode == "tables_only":
                    tables = [doc for doc in first_pass_data if doc.metadata.get('category') == 'Table']
                    all_docs.extend(tables)
                    logger.info(f"Extracted {len(tables)} tables")
                    
                elif extract_mode == "images_only":
                    images = [doc for doc in first_pass_data if doc.metadata.get('category') == 'Image']
                    all_docs.extend(images)
                    logger.info(f"Extracted {len(images)} images")
                    
                elif extract_mode == "text_and_tables":
                    tables = [doc for doc in first_pass_data if doc.metadata.get('category') == 'Table']
                    all_docs.extend(tables)
                    logger.info(f"Extracted {len(tables)} tables")
                    
                else:  # all
                    tables = [doc for doc in first_pass_data if doc.metadata.get('category') == 'Table']
                    images = [doc for doc in first_pass_data if doc.metadata.get('category') == 'Image']
                    all_docs.extend(tables + images)
                    logger.info(f"Extracted {len(tables)} tables and {len(images)} images")
                    
            except Exception as e:
                logger.error(f"Error in first pass extraction: {e}")
                raise
    
    # Second pass: Extract text chunks (if needed)
    if extract_mode in ["text_only", "all", "text_and_tables"]:
        logger.info("Second pass: Extracting text chunks...")
        try:
            loader = UnstructuredPDFLoader(
                file_path=pdf_path,
                strategy=config.pdf_extraction.strategy,
                extract_images_in_pdf=False,
                infer_table_structure=False,
                chunking_strategy=config.pdf_extraction.chunking_strategy,
                max_characters=config.pdf_extraction.max_characters,
                new_after_n_chars=config.pdf_extraction.new_after_n_chars,
                combine_text_under_n_chars=config.pdf_extraction.combine_text_under_n_chars,
                mode='elements',
                image_output_dir_path=config.image_processing.output_dir
            )
            second_pass_data = loader.load()
            
            # Filter out tables and images from second pass (already handled in first pass)
            text_docs = [
                doc for doc in second_pass_data 
                if doc.metadata.get('category', '').strip() not in ('Table', 'Image')
            ]
            
            all_docs.extend(text_docs)
            logger.info(f"Extracted {len(text_docs)} text chunks")
            
        except Exception as e:
            logger.error(f"Error in second pass extraction: {e}")
            raise
    
    logger.info(f"Total documents extracted: {len(all_docs)}")
    return all_docs


def build_page_context_map(documents: List[Document]) -> Dict[int, str]:
    """
    Build a mapping from page numbers to context text for use in table processing.
    
    Args:
        documents: List of extracted documents.
        
    Returns:
        Dictionary mapping page numbers to concatenated text content.
    """
    context_map: Dict[int, str] = {}
    
    for doc in documents:
        try:
            page_no = int(doc.metadata.get("page_number", 0))
            if page_no > 0:
                if page_no not in context_map:
                    context_map[page_no] = []
                context_map[page_no].append(doc.page_content or "")
        except (ValueError, TypeError):
            continue
    
    # Concatenate all text for each page
    context_map = {k: "\n".join(v) for k, v in context_map.items()}
    
    logger.info(f"Built context map for {len(context_map)} pages")
    return context_map


def categorize_documents(documents: List[Document]) -> Dict[str, List[Document]]:
    """
    Categorize extracted documents by their type.
    
    Args:
        documents: List of extracted documents.
        
    Returns:
        Dictionary with categories as keys and lists of documents as values.
    """
    categories = {
        'tables': [],
        'images': [],
        'text': []
    }
    
    for doc in documents:
        category = doc.metadata.get('category', '').strip()
        
        if category == 'Table':
            categories['tables'].append(doc)
        elif category == 'Image':
            categories['images'].append(doc)
        else:
            categories['text'].append(doc)
    
    logger.info(f"Document categorization: {len(categories['tables'])} tables, "
                f"{len(categories['images'])} images, {len(categories['text'])} text chunks")
    
    return categories
