"""
Image processing module for the Multimodal RAG Pipeline.

This module handles the processing of extracted images, including:
- Image quality assessment and classification
- LLM-based image summarization
- Metadata enrichment
"""

import os
import logging
from typing import List, Dict, Any
from langchain.schema import Document
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage

from utils import encode_image_to_base64, clean_extracted_images

logger = logging.getLogger(__name__)


def create_llm_client(config: Any) -> ChatOpenAI:
    """
    Create and configure LLM client for image processing.
    
    Args:
        config: Configuration object with LLM settings.
        
    Returns:
        Configured ChatOpenAI client.
        
    Raises:
        ValueError: If API key is not configured.
    """
    if not config.llm.api_key or config.llm.api_key == "None":
        raise ValueError("OPENAI_API_KEY environment variable is not set.")
    
    return ChatOpenAI(
        model=config.llm.model_name,
        temperature=config.llm.temperature,
        max_tokens=config.llm.max_tokens,
        openai_api_key=config.llm.api_key
    )


def summarize_image(image_path: str, config: Any) -> str:
    """
    Generate a summary of an image using LLM vision capabilities.
    
    Args:
        image_path: Path to the image file.
        config: Configuration object with LLM settings.
        
    Returns:
        Text summary of the image content.
        
    Raises:
        FileNotFoundError: If the image file doesn't exist.
        Exception: If there's an error during LLM processing.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    prompt = (
        "You are a medical AI assistant specializing in Hashimoto's disease. "
        "You will be provided with an image, which may contain medical scans, histology slides, "
        "diagrams, lab reports, or infographics. "
        "Write a concise, retrieval-optimized summary highlighting key medical findings, "
        "terminology, and relevance to Hashimoto's disease. "
        "Avoid prefatory phrases (e.g., 'This image shows'). "
        "Focus on factual, diagnostic, or research-relevant content that would help "
        "healthcare professionals or researchers quickly identify the image in a medical database."
    )
    
    try:
        chat = create_llm_client(config)
        
        # Encode image to base64
        base64_image = encode_image_to_base64(image_path)
        
        msg = chat.invoke([
            HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ]
            )
        ])
        
        result = msg.content if isinstance(msg.content, str) else str(msg.content)
        logger.info(f"Successfully summarized image: {os.path.basename(image_path)}")
        
        return result
        
    except Exception as e:
        logger.error(f"Error summarizing image {image_path}: {e}")
        raise


def process_images(
    image_documents: List[Document],
    config: Any
) -> List[Document]:
    """
    Process image documents by generating summaries using LLM.
    
    Args:
        image_documents: List of image documents to process.
        config: Configuration object.
        
    Returns:
        List of processed image documents with summaries.
    """
    logger.info(f"Processing {len(image_documents)} images...")
    
    # First, clean and classify extracted images
    logger.info("Cleaning and classifying extracted images...")
    clean_extracted_images(config)
    
    processed_images = []
    
    for i, image_doc in enumerate(image_documents):
        try:
            logger.info(f"Processing image {i+1}/{len(image_documents)}")
            
            # Get image path from metadata
            image_path = image_doc.metadata.get("image_path")
            
            if not image_path or not os.path.exists(image_path):
                logger.warning(f"Image path not found or file doesn't exist: {image_path}")
                # Keep original document if image path is invalid
                processed_images.append(image_doc)
                continue
            
            # Generate image summary
            summary = summarize_image(image_path, config)
            
            # Create updated document with summary
            updated_doc = Document(
                page_content=summary,
                metadata={
                    **image_doc.metadata,
                    "processed": True,
                    "summary_generated": True
                }
            )
            
            processed_images.append(updated_doc)
            logger.info(f"Successfully processed image {i+1}")
            
        except Exception as e:
            logger.error(f"Failed to process image {i+1}: {e}")
            # Keep original document if processing fails
            processed_images.append(image_doc)
            continue
    
    logger.info(f"Successfully processed {len(processed_images)} images")
    return processed_images


def validate_image_metadata(image_doc: Document) -> bool:
    """
    Validate that an image document has required metadata.
    
    Args:
        image_doc: Image document to validate.
        
    Returns:
        True if metadata is valid, False otherwise.
    """
    required_fields = ["image_path", "category"]
    
    for field in required_fields:
        if field not in image_doc.metadata:
            logger.warning(f"Missing required metadata field: {field}")
            return False
    
    if image_doc.metadata.get("category") != "Image":
        logger.warning("Document category is not 'Image'")
        return False
    
    return True


def get_image_statistics(image_documents: List[Document]) -> Dict[str, Any]:
    """
    Get statistics about image documents.
    
    Args:
        image_documents: List of image documents.
        
    Returns:
        Dictionary containing image statistics.
    """
    total_images = len(image_documents)
    valid_images = sum(1 for doc in image_documents if validate_image_metadata(doc))
    existing_files = sum(
        1 for doc in image_documents 
        if doc.metadata.get("image_path") and os.path.exists(doc.metadata["image_path"])
    )
    
    return {
        "total_images": total_images,
        "valid_metadata": valid_images,
        "existing_files": existing_files,
        "missing_files": valid_images - existing_files
    }
