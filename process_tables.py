"""
Table processing module for the Multimodal RAG Pipeline.

This module handles the processing of extracted tables, including:
- Cropping table images from PDF coordinates
- Converting tables to markdown format using LLM
- Handling complex table structures
"""

import os
import logging
from typing import Dict, Any, List, Optional
from PIL import Image
import fitz  # PyMuPDF
from langchain.schema import Document
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage

from utils import encode_image_to_base64, sanitize_filename

logger = logging.getLogger(__name__)


def create_llm_client(config: Any) -> ChatOpenAI:
    """
    Create and configure LLM client for table processing.
    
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


def crop_table_image_from_metadata(
    doc_meta: Dict[str, Any], 
    config: Any
) -> str:
    """
    Crop a table image from PDF using metadata coordinates.
    
    Args:
        doc_meta: Document metadata containing table coordinates and page info.
        config: Configuration object with image processing settings.
        
    Returns:
        Path to the cropped table image file.
        
    Raises:
        Exception: If there's an error during cropping.
    """
    pdf_path = doc_meta["source"]
    page_number = int(doc_meta["page_number"]) - 1  # Convert to 0-based index
    coords = doc_meta["coordinates"]["points"]
    layout_width = doc_meta["coordinates"]["layout_width"]
    layout_height = doc_meta["coordinates"]["layout_height"]
    table_id = doc_meta.get("element_id", "table")
    
    try:
        # Open PDF and get page
        doc = fitz.open(pdf_path)
        page = doc[page_number]
        
        # Create high-resolution matrix for better quality
        scale_factor = config.image_processing.table_scale_factor
        mat = fitz.Matrix(scale_factor, scale_factor)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        
        # Calculate scaling factors
        scale_x = pix.width / layout_width
        scale_y = pix.height / layout_height
        
        # Calculate crop coordinates
        x0 = int(coords[0][0] * scale_x)
        y0 = int(coords[0][1] * scale_y)
        x1 = int(coords[2][0] * scale_x)
        y1 = int(coords[2][1] * scale_y)
        
        # Apply padding
        padding = config.image_processing.crop_padding_px
        if padding > 0:
            x0 = max(0, x0 - padding)
            y0 = max(0, y0 - padding)
            x1 = min(pix.width, x1 + padding)
            y1 = min(pix.height, y1 + padding)
        
        # Crop the image
        cropped = img.crop((x0, y0, x1, y1))
        
        # Ensure output directory exists
        os.makedirs(config.image_processing.table_output_dir, exist_ok=True)
        
        # Generate output filename
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        safe_table_id = sanitize_filename(str(table_id))
        out_filename = f"{base_name}_page{page_number+1}_{safe_table_id}_table.jpg"
        out_path = os.path.join(config.image_processing.table_output_dir, out_filename)
        
        # Save cropped image
        cropped.save(out_path, quality=95)
        logger.info(f"Cropped table saved to: {out_path}")
        
        return os.path.abspath(out_path)
        
    except Exception as e:
        logger.error(f"Error cropping table image: {e}")
        raise


def extract_table_markdown(
    image_path: str, 
    page_context: Optional[str],
    config: Any
) -> str:
    """
    Extract table content from image and convert to markdown format using LLM.
    
    Args:
        image_path: Path to the table image.
        page_context: Optional page context text for better extraction.
        config: Configuration object with LLM settings.
        
    Returns:
        Markdown-formatted table content.
        
    Raises:
        Exception: If there's an error during LLM processing.
    """
    prompt = f"""
You are an OCR-like extractor that converts a table image to valid Markdown table only.
If context is provided, include it as a short paragraph before the table.

Context:
{page_context or "(no extra context)"}

Instructions:
- Preserve headers, merged headers by repeating values per spanned cell.
- Use '|' and '---' for Markdown table formatting.
- Use '<br>' for line breaks inside a cell.
- If some cell is unreadable, write 'null'.
- Ensure the table is properly formatted and readable.
- Return only the context (if any) and the Markdown table.

Return only the context (if any) and the Markdown table.
"""
    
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
        logger.info(f"Successfully extracted table markdown from {os.path.basename(image_path)}")
        
        return result
        
    except Exception as e:
        logger.error(f"Error extracting table markdown from {image_path}: {e}")
        raise


def process_tables(
    table_documents: List[Document],
    page_context_map: Dict[int, str],
    config: Any
) -> List[Document]:
    """
    Process table documents by cropping images and converting to markdown.
    
    Args:
        table_documents: List of table documents to process.
        page_context_map: Mapping of page numbers to context text.
        config: Configuration object.
        
    Returns:
        List of processed table documents with markdown content.
    """
    logger.info(f"Processing {len(table_documents)} tables...")
    
    processed_tables = []
    
    for i, table_doc in enumerate(table_documents):
        try:
            logger.info(f"Processing table {i+1}/{len(table_documents)}")
            
            # Crop table image from PDF
            table_img_path = crop_table_image_from_metadata(table_doc.metadata, config)
            
            # Get page context for better extraction
            page_no = int(table_doc.metadata.get("page_number", -1))
            page_context = page_context_map.get(page_no, "")
            
            # Extract table as markdown
            md_table = extract_table_markdown(table_img_path, page_context, config)
            
            # Create updated document with markdown content
            updated_doc = Document(
                page_content=md_table,
                metadata={
                    **table_doc.metadata,
                    "table_image_path": table_img_path,
                    "processed": True
                }
            )
            
            processed_tables.append(updated_doc)
            logger.info(f"Successfully processed table {i+1}")
            
        except Exception as e:
            logger.error(f"Failed to process table {i+1}: {e}")
            # Keep original document if processing fails
            processed_tables.append(table_doc)
            continue
    
    logger.info(f"Successfully processed {len(processed_tables)} tables")
    return processed_tables
