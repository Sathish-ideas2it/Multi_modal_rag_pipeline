"""
Batch processing module for the Multimodal RAG Pipeline.

This module handles processing multiple PDF files efficiently with:
- Parallel processing capabilities
- Progress tracking
- Error handling and recovery
- Consolidated output management
"""

import os
import logging
import time
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from config import PipelineConfig
from extract import extract_pdf_content, categorize_documents, build_page_context_map
from process_tables import process_tables
from process_images import process_images
from storage import save_to_json, save_processing_summary, validate_document_structure
from embeddings import generate_embeddings, store_in_chromadb
from utils import create_safe_metadata

logger = logging.getLogger(__name__)


@dataclass
class ProcessingResult:
    """Result of processing a single PDF file."""
    
    pdf_path: str
    success: bool
    documents: List[Any]
    error_message: Optional[str] = None
    processing_time: float = 0.0
    document_count: int = 0
    categories: Dict[str, int] = None
    
    def __post_init__(self):
        if self.categories is None:
            self.categories = {}
        if self.documents is None:
            self.documents = []


class BatchProcessor:
    """
    Batch processor for handling multiple PDF files.
    
    This class provides efficient processing of multiple PDFs with:
    - Parallel processing capabilities
    - Progress tracking and reporting
    - Error handling and recovery
    - Consolidated output management
    """
    
    def __init__(self, base_config: PipelineConfig, max_workers: int = 4):
        """
        Initialize the batch processor.
        
        Args:
            base_config: Base configuration to use for all PDFs.
            max_workers: Maximum number of parallel workers.
        """
        self.base_config = base_config
        self.max_workers = max_workers
        self.results: List[ProcessingResult] = []
        
    def process_single_pdf(self, pdf_path: str) -> ProcessingResult:
        """
        Process a single PDF file.
        
        Args:
            pdf_path: Path to the PDF file to process.
            
        Returns:
            ProcessingResult containing the results of processing.
        """
        start_time = time.time()
        
        try:
            logger.info(f"Processing PDF: {pdf_path}")
            
            # Create a copy of the base config for this PDF
            config = self._create_pdf_specific_config(pdf_path)
            
            # Ensure directories exist
            config.ensure_directories()
            
            # Extract content from PDF
            all_docs = extract_pdf_content(
                pdf_path=pdf_path,
                config=config,
                extract_mode=config.extract_mode
            )
            
            if not all_docs:
                return ProcessingResult(
                    pdf_path=pdf_path,
                    success=False,
                    documents=[],
                    error_message="No documents extracted from PDF",
                    processing_time=time.time() - start_time
                )
            
            # Categorize documents
            categories = categorize_documents(all_docs)
            category_counts = {k: len(v) for k, v in categories.items()}
            
            # Build page context map
            page_context_map = build_page_context_map(all_docs)
            
            # Process documents based on categories
            processed_docs = []
            
            # Process tables
            if categories['tables'] and config.extract_mode in ["tables_only", "all"]:
                processed_tables = process_tables(
                    table_documents=categories['tables'],
                    page_context_map=page_context_map,
                    config=config
                )
                processed_docs.extend(processed_tables)
            
            # Process images
            if categories['images'] and config.extract_mode in ["images_only", "all"]:
                processed_images = process_images(
                    image_documents=categories['images'],
                    config=config
                )
                processed_docs.extend(processed_images)
            
            # Add text documents
            if categories['text'] and config.extract_mode in ["text_only", "all"]:
                processed_docs.extend(categories['text'])
            
            # Validate document structure
            validation_results = validate_document_structure(processed_docs)
            
            processing_time = time.time() - start_time
            
            logger.info(f"Successfully processed {pdf_path}: {len(processed_docs)} documents in {processing_time:.2f}s")
            
            return ProcessingResult(
                pdf_path=pdf_path,
                success=True,
                documents=processed_docs,
                processing_time=processing_time,
                document_count=len(processed_docs),
                categories=category_counts
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"Error processing {pdf_path}: {str(e)}"
            logger.error(error_msg)
            
            return ProcessingResult(
                pdf_path=pdf_path,
                success=False,
                documents=[],
                error_message=error_msg,
                processing_time=processing_time
            )
    
    def _create_pdf_specific_config(self, pdf_path: str) -> PipelineConfig:
        """
        Create a PDF-specific configuration based on the base config.
        
        Args:
            pdf_path: Path to the PDF file.
            
        Returns:
            PipelineConfig specific to this PDF.
        """
        # Create a copy of the base config
        config_dict = self.base_config.dict()
        
        # Update PDF-specific settings
        pdf_name = Path(pdf_path).stem
        config_dict.update({
            'pdf_path': pdf_path,
            'output_dir': os.path.join(self.base_config.output_dir, pdf_name),
            'output_json': f"{pdf_name}_preprocessed_docs.json"
        })
        
        return PipelineConfig(**config_dict)
    
    def process_pdfs_sequential(self, pdf_paths: List[str]) -> List[ProcessingResult]:
        """
        Process multiple PDFs sequentially.
        
        Args:
            pdf_paths: List of PDF file paths to process.
            
        Returns:
            List of ProcessingResult objects.
        """
        logger.info(f"Processing {len(pdf_paths)} PDFs sequentially...")
        
        results = []
        for i, pdf_path in enumerate(pdf_paths, 1):
            logger.info(f"Processing PDF {i}/{len(pdf_paths)}: {pdf_path}")
            result = self.process_single_pdf(pdf_path)
            results.append(result)
            
            if result.success:
                logger.info(f"✓ Successfully processed {pdf_path}")
            else:
                logger.error(f"✗ Failed to process {pdf_path}: {result.error_message}")
        
        self.results = results
        return results
    
    def process_pdfs_parallel(self, pdf_paths: List[str]) -> List[ProcessingResult]:
        """
        Process multiple PDFs in parallel.
        
        Args:
            pdf_paths: List of PDF file paths to process.
            
        Returns:
            List of ProcessingResult objects.
        """
        logger.info(f"Processing {len(pdf_paths)} PDFs in parallel with {self.max_workers} workers...")
        
        results = []
        completed = 0
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_pdf = {
                executor.submit(self.process_single_pdf, pdf_path): pdf_path 
                for pdf_path in pdf_paths
            }
            
            # Process completed tasks
            for future in as_completed(future_to_pdf):
                pdf_path = future_to_pdf[future]
                completed += 1
                
                try:
                    result = future.result()
                    results.append(result)
                    
                    if result.success:
                        logger.info(f"✓ [{completed}/{len(pdf_paths)}] Successfully processed {pdf_path}")
                    else:
                        logger.error(f"✗ [{completed}/{len(pdf_paths)}] Failed to process {pdf_path}: {result.error_message}")
                        
                except Exception as e:
                    logger.error(f"✗ [{completed}/{len(pdf_paths)}] Unexpected error processing {pdf_path}: {e}")
                    results.append(ProcessingResult(
                        pdf_path=pdf_path,
                        success=False,
                        documents=[],
                        error_message=f"Unexpected error: {str(e)}"
                    ))
        
        self.results = results
        return results
    
    def save_batch_results(self, output_dir: str) -> Dict[str, str]:
        """
        Save batch processing results to files.
        
        Args:
            output_dir: Directory to save results.
            
        Returns:
            Dictionary mapping result types to file paths.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Collect all successful documents
        all_documents = []
        for result in self.results:
            if result.success:
                all_documents.extend(result.documents)
        
        # Save consolidated documents
        consolidated_path = os.path.join(output_dir, "consolidated_documents.json")
        if all_documents:
            save_to_json(all_documents, consolidated_path)
        
        # Save batch summary
        summary_path = os.path.join(output_dir, "batch_processing_summary.json")
        self._save_batch_summary(summary_path)
        
        # Save individual results
        individual_results_path = os.path.join(output_dir, "individual_results.json")
        self._save_individual_results(individual_results_path)
        
        return {
            'consolidated_documents': consolidated_path,
            'batch_summary': summary_path,
            'individual_results': individual_results_path
        }
    
    def _save_batch_summary(self, output_path: str) -> None:
        """Save a summary of the batch processing results."""
        summary = {
            'total_pdfs': len(self.results),
            'successful_pdfs': sum(1 for r in self.results if r.success),
            'failed_pdfs': sum(1 for r in self.results if not r.success),
            'total_documents': sum(r.document_count for r in self.results if r.success),
            'total_processing_time': sum(r.processing_time for r in self.results),
            'average_processing_time': sum(r.processing_time for r in self.results) / len(self.results) if self.results else 0,
            'category_totals': self._get_category_totals(),
            'failed_pdfs': [r.pdf_path for r in self.results if not r.success],
            'error_summary': self._get_error_summary()
        }
        
        import json
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Batch summary saved to: {output_path}")
    
    def _save_individual_results(self, output_path: str) -> None:
        """Save individual processing results."""
        results_data = []
        for result in self.results:
            result_dict = {
                'pdf_path': result.pdf_path,
                'success': result.success,
                'document_count': result.document_count,
                'processing_time': result.processing_time,
                'categories': result.categories,
                'error_message': result.error_message
            }
            results_data.append(result_dict)
        
        import json
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Individual results saved to: {output_path}")
    
    def _get_category_totals(self) -> Dict[str, int]:
        """Get total counts for each document category."""
        totals = {'tables': 0, 'images': 0, 'text': 0}
        for result in self.results:
            if result.success and result.categories:
                for category, count in result.categories.items():
                    totals[category] = totals.get(category, 0) + count
        return totals
    
    def _get_error_summary(self) -> Dict[str, int]:
        """Get a summary of error types."""
        error_counts = {}
        for result in self.results:
            if not result.success and result.error_message:
                error_type = result.error_message.split(':')[0] if ':' in result.error_message else 'Unknown'
                error_counts[error_type] = error_counts.get(error_type, 0) + 1
        return error_counts
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get processing statistics.
        
        Returns:
            Dictionary containing processing statistics.
        """
        successful_results = [r for r in self.results if r.success]
        failed_results = [r for r in self.results if not r.success]
        
        return {
            'total_pdfs': len(self.results),
            'successful_pdfs': len(successful_results),
            'failed_pdfs': len(failed_results),
            'success_rate': len(successful_results) / len(self.results) if self.results else 0,
            'total_documents': sum(r.document_count for r in successful_results),
            'total_processing_time': sum(r.processing_time for r in self.results),
            'average_processing_time': sum(r.processing_time for r in self.results) / len(self.results) if self.results else 0,
            'category_totals': self._get_category_totals()
        }


def process_multiple_pdfs(
    pdf_paths: List[str],
    config: PipelineConfig,
    parallel: bool = True,
    max_workers: int = 4,
    save_results: bool = True
) -> Tuple[List[ProcessingResult], Dict[str, str]]:
    """
    Process multiple PDF files with batch processing.
    
    Args:
        pdf_paths: List of PDF file paths to process.
        config: Base configuration for processing.
        parallel: Whether to process PDFs in parallel.
        max_workers: Maximum number of parallel workers (if parallel=True).
        save_results: Whether to save batch results to files.
        
    Returns:
        Tuple of (processing_results, output_files).
    """
    logger.info(f"Starting batch processing of {len(pdf_paths)} PDFs...")
    
    # Validate PDF paths
    valid_paths = []
    for pdf_path in pdf_paths:
        if os.path.exists(pdf_path) and pdf_path.lower().endswith('.pdf'):
            valid_paths.append(pdf_path)
        else:
            logger.warning(f"Skipping invalid PDF path: {pdf_path}")
    
    if not valid_paths:
        logger.error("No valid PDF files found!")
        return [], {}
    
    logger.info(f"Processing {len(valid_paths)} valid PDF files...")
    
    # Create batch processor
    processor = BatchProcessor(config, max_workers=max_workers)
    
    # Process PDFs
    if parallel:
        results = processor.process_pdfs_parallel(valid_paths)
    else:
        results = processor.process_pdfs_sequential(valid_paths)
    
    # Save results if requested
    output_files = {}
    if save_results:
        output_files = processor.save_batch_results(config.output_dir)
    
    # Print summary
    stats = processor.get_statistics()
    logger.info(f"Batch processing completed:")
    logger.info(f"  - Total PDFs: {stats['total_pdfs']}")
    logger.info(f"  - Successful: {stats['successful_pdfs']}")
    logger.info(f"  - Failed: {stats['failed_pdfs']}")
    logger.info(f"  - Success rate: {stats['success_rate']:.1%}")
    logger.info(f"  - Total documents: {stats['total_documents']}")
    logger.info(f"  - Total processing time: {stats['total_processing_time']:.2f}s")
    
    return results, output_files
