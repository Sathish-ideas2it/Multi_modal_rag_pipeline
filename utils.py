"""
Utility functions for the Multimodal RAG Pipeline.

This module contains helper functions for image processing, encoding,
file operations, and other common utilities used throughout the pipeline.
"""

import os
import base64
import shutil
import logging
from typing import Dict, Any, Tuple
from PIL import Image

logger = logging.getLogger(__name__)


def encode_image_to_base64(image_path: str) -> str:
    """
    Encode an image file to base64 string.
    
    Args:
        image_path: Path to the image file.
        
    Returns:
        Base64 encoded string of the image.
        
    Raises:
        FileNotFoundError: If the image file doesn't exist.
        IOError: If there's an error reading the image file.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except IOError as e:
        raise IOError(f"Error reading image file {image_path}: {e}")


def classify_and_move_image(
    image_path: str, 
    config: Any,
    output_dirs: Dict[str, str]
) -> str:
    """
    Classify an image based on size and quality, then move it to appropriate directory.
    
    Args:
        image_path: Path to the image file.
        config: Configuration object with image processing settings.
        output_dirs: Dictionary mapping classification to output directories.
        
    Returns:
        Classification string: 'junk', 'maybe_useful', or 'keep'.
        
    Raises:
        FileNotFoundError: If the image file doesn't exist.
        Exception: If there's an error processing the image.
    """
    try:
        file_size = os.path.getsize(image_path)
        with Image.open(image_path) as img:
            width, height = img.size

        # Check if image is too small/low quality
        if (width < config.image_processing.tiny_resolution[0] or 
            height < config.image_processing.tiny_resolution[1] or 
            file_size < config.image_processing.tiny_filesize):
            
            dest_path = os.path.join(output_dirs['junk'], os.path.basename(image_path))
            shutil.move(image_path, dest_path)
            logger.info(f"Moved {os.path.basename(image_path)} to junk directory")
            return "junk"

        # Check if image might be useful (small but not tiny)
        if (config.image_processing.maybe_min_res[0] <= width <= config.image_processing.maybe_max_res[0] and
            config.image_processing.maybe_min_res[1] <= height <= config.image_processing.maybe_max_res[1] and
            config.image_processing.maybe_min_filesize <= file_size <= config.image_processing.maybe_max_filesize):
            
            dest_path = os.path.join(output_dirs['maybe_useful'], os.path.basename(image_path))
            shutil.move(image_path, dest_path)
            logger.info(f"Moved {os.path.basename(image_path)} to maybe_useful directory")
            return "maybe_useful"

        return "keep"
        
    except Exception as exc:
        logger.error(f"Error processing image {image_path}: {exc}")
        return "error"


def clean_extracted_images(config: Any) -> None:
    """
    Clean and classify all extracted images in the figures directory.
    
    Args:
        config: Configuration object with image processing settings.
        
    Returns:
        None
    """
    figures_dir = config.image_processing.output_dir
    if not os.path.isdir(figures_dir):
        logger.warning(f"Figures directory does not exist: {figures_dir}")
        return
    
    output_dirs = {
        'junk': config.image_processing.junk_dir,
        'maybe_useful': config.image_processing.maybe_useful_dir,
        'keep': figures_dir
    }
    
    # Ensure all directories exist
    for directory in output_dirs.values():
        os.makedirs(directory, exist_ok=True)
    
    processed_count = 0
    for filename in os.listdir(figures_dir):
        if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
            
        path = os.path.join(figures_dir, filename)
        if os.path.isfile(path):
            status = classify_and_move_image(path, config, output_dirs)
            logger.info(f"{filename} -> {status}")
            processed_count += 1
    
    logger.info(f"Processed {processed_count} images")


def get_image_dimensions(image_path: str) -> Tuple[int, int]:
    """
    Get the dimensions of an image file.
    
    Args:
        image_path: Path to the image file.
        
    Returns:
        Tuple of (width, height) in pixels.
        
    Raises:
        FileNotFoundError: If the image file doesn't exist.
        Exception: If there's an error reading the image.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    try:
        with Image.open(image_path) as img:
            return img.size
    except Exception as e:
        raise Exception(f"Error reading image dimensions for {image_path}: {e}")


def get_file_size_mb(file_path: str) -> float:
    """
    Get file size in megabytes.
    
    Args:
        file_path: Path to the file.
        
    Returns:
        File size in megabytes.
        
    Raises:
        FileNotFoundError: If the file doesn't exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    size_bytes = os.path.getsize(file_path)
    return size_bytes / (1024 * 1024)


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename by removing or replacing invalid characters.
    
    Args:
        filename: Original filename.
        
    Returns:
        Sanitized filename safe for filesystem operations.
    """
    # Replace invalid characters with underscores
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        filename = filename.replace(char, '_')
    
    # Remove leading/trailing spaces and dots
    filename = filename.strip(' .')
    
    # Ensure filename is not empty
    if not filename:
        filename = "unnamed_file"
    
    return filename


def create_safe_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create metadata safe for ChromaDB storage by converting complex types to strings.
    
    Args:
        metadata: Original metadata dictionary.
        
    Returns:
        Metadata dictionary with all values converted to ChromaDB-safe types.
    """
    import json
    
    safe_metadata = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe_metadata[key] = value
        else:
            # Serialize lists/dicts to JSON string
            try:
                safe_metadata[key] = json.dumps(value)
            except (TypeError, ValueError):
                # Fallback to string representation
                safe_metadata[key] = str(value)
    
    return safe_metadata
