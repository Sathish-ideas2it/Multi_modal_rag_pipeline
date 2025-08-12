"""
Multimodal RAG Pipeline

A production-ready pipeline for extracting and processing text, tables, and images from PDFs
for Retrieval-Augmented Generation (RAG) applications.
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"

from .config import PipelineConfig
from .extract import extract_pdf_content
from .process_tables import process_tables
from .process_images import process_images
from .storage import save_to_json, load_from_json
from .embeddings import generate_embeddings
from .batch_processor import process_multiple_pdfs, BatchProcessor, ProcessingResult

__all__ = [
    "PipelineConfig",
    "extract_pdf_content",
    "process_tables", 
    "process_images",
    "save_to_json",
    "load_from_json",
    "generate_embeddings",
    "process_multiple_pdfs",
    "BatchProcessor",
    "ProcessingResult"
]
