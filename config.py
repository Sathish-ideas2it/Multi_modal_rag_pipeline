"""
Configuration management for the Multimodal RAG Pipeline.

This module provides Pydantic models for type-safe configuration validation
and management of pipeline settings.
"""

import os
import yaml
from pathlib import Path
from typing import Literal, Optional, List
from pydantic import BaseModel, Field, validator, model_validator, field_validator
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class LLMConfig(BaseModel):
    """Configuration for LLM models used in the pipeline."""
    
    model_name: str = Field(default="gpt-4o", description="LLM model name")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="Model temperature")
    max_tokens: Optional[int] = Field(default=None, description="Maximum tokens for responses")
    api_key: Optional[str] = Field(default=None, description="API key for LLM service")
    
    @validator('api_key', pre=True, always=True)
    def set_api_key(cls, v):
        """Set API key from environment if not provided."""
        return v or os.getenv("OPENAI_API_KEY")


class ChromaConfig(BaseModel):
    """Configuration for ChromaDB storage."""
    
    persist_directory: str = Field(default="./chroma_db", description="ChromaDB persistence directory")
    collection_name: str = Field(default="multimodal_docs", description="Collection name")
    embedding_model: str = Field(default="text-embedding-3-small", description="Embedding model name")


class ImageProcessingConfig(BaseModel):
    """Configuration for image processing settings."""
    
    output_dir: str = Field(default="./figures", description="Directory for extracted images")
    table_output_dir: str = Field(default="./figures_table", description="Directory for table images")
    maybe_useful_dir: str = Field(default="./figures_maybe_useful", description="Directory for potentially useful images")
    junk_dir: str = Field(default="./figures_junk", description="Directory for low-quality images")
    
    # Image quality thresholds
    tiny_resolution: tuple[int, int] = Field(default=(50, 50), description="Minimum resolution for useful images")
    tiny_filesize: int = Field(default=10 * 1024, description="Minimum file size in bytes")
    maybe_min_res: tuple[int, int] = Field(default=(50, 50), description="Minimum resolution for maybe useful images")
    maybe_max_res: tuple[int, int] = Field(default=(200, 200), description="Maximum resolution for maybe useful images")
    maybe_min_filesize: int = Field(default=10 * 1024, description="Minimum file size for maybe useful images")
    maybe_max_filesize: int = Field(default=80 * 1024, description="Maximum file size for maybe useful images")
    
    # Table cropping settings
    crop_padding_px: int = Field(default=12, description="Padding around cropped tables")
    table_scale_factor: float = Field(default=4.0, description="Scale factor for table image extraction")


class ImageProcessingConfig(BaseModel):
    """Configuration for image processing settings."""
    
    output_dir: str = Field(default="./figures", description="Directory for extracted images")
    table_output_dir: str = Field(default="./figures_table", description="Directory for table images")
    maybe_useful_dir: str = Field(default="./figures_maybe_useful", description="Directory for potentially useful images")
    junk_dir: str = Field(default="./figures_junk", description="Directory for low-quality images")
    
    # Image quality thresholds
    tiny_resolution: tuple[int, int] = Field(default=(50, 50), description="Minimum resolution for useful images")
    tiny_filesize: int = Field(default=10 * 1024, description="Minimum file size in bytes")
    maybe_min_res: tuple[int, int] = Field(default=(50, 50), description="Minimum resolution for maybe useful images")
    maybe_max_res: tuple[int, int] = Field(default=(200, 200), description="Maximum resolution for maybe useful images")
    maybe_min_filesize: int = Field(default=10 * 1024, description="Minimum file size for maybe useful images")
    maybe_max_filesize: int = Field(default=80 * 1024, description="Maximum file size for maybe useful images")
    
    # Table cropping settings
    crop_padding_px: int = Field(default=12, description="Padding around cropped tables")
    table_scale_factor: float = Field(default=4.0, description="Scale factor for table image extraction")


class PDFExtractionConfig(BaseModel):
    """Configuration for PDF extraction settings."""
    
    strategy: str = Field(default="hi_res", description="PDF extraction strategy")
    chunking_strategy: str = Field(default="by_title", description="Text chunking strategy")
    max_characters: int = Field(default=4000, description="Maximum characters per chunk")
    new_after_n_chars: int = Field(default=4000, description="Start new chunk after N characters")
    combine_text_under_n_chars: int = Field(default=2000, description="Combine text under N characters")


class PipelineConfigSection(BaseModel):
    """Configuration for pipeline workflow settings."""
    
    chroma_ingestion: bool = Field(default=False, description="Enable ChromaDB ingestion")
    page_separator: str = Field(default="===PDF_SEPARATOR===", description="Separator between PDFs in JSON")


class BatchProcessingConfig(BaseModel):
    """Configuration for batch processing settings."""
    
    max_pdfs_per_batch: int = Field(default=10, description="Process PDFs in batches of N")
    token_limit_per_batch: int = Field(default=300000, description="Token limit for embedding batches")
    enable_parallel_processing: bool = Field(default=False, description="Enable parallel PDF processing")


class PipelineConfig(BaseModel):
    """Main configuration for the Multimodal RAG Pipeline."""
    
    # Core settings
    pdf_path: Optional[str] = Field(default=None, description="Path to a single PDF file")
    pdf_directory: Optional[str] = Field(default=None, description="Path to directory containing PDFs")
    output_dir: str = Field(default="./outputs", description="Main output directory")
    extract_mode: Literal["text_only", "tables_only", "images_only", "all", "text_and_tables"] = Field(
        default="all", description="What content to extract from documents"
    )
    batch_mode: bool = Field(default=False, description="Whether to process multiple documents in batch mode")
    recursive_search: bool = Field(default=True, description="Search recursively in subdirectories")
    
    # Sub-configurations
    llm: LLMConfig = Field(default_factory=LLMConfig, description="LLM configuration")
    chroma: ChromaConfig = Field(default_factory=ChromaConfig, description="ChromaDB configuration")
    image_processing: ImageProcessingConfig = Field(
        default_factory=ImageProcessingConfig, description="Image processing configuration"
    )
    pdf_extraction: PDFExtractionConfig = Field(
        default_factory=PDFExtractionConfig, description="PDF extraction configuration"
    )
    pipeline: PipelineConfigSection = Field(
        default_factory=PipelineConfigSection, description="Pipeline workflow configuration"
    )
    
    # Output files
    output_json: str = Field(default="preprocessed_docs.json", description="Output JSON filename")
    page_context_json: Optional[str] = Field(default=None, description="Page context JSON file")
    
    @validator('pdf_path')
    def validate_pdf_path(cls, v):
        """Validate that the PDF file exists."""
        if v is None:
            return v
        
        if not os.path.exists(v):
            raise ValueError(f"PDF file not found: {v}")
        
        if not v.lower().endswith('.pdf'):
            raise ValueError(f"File must be a PDF: {v}")
        return v
    
    @validator('pdf_directory')
    def validate_pdf_directory(cls, v):
        """Validate that the directory exists and contains PDFs."""
        if v is None:
            return v
        
        if not os.path.exists(v):
            raise ValueError(f"Directory not found: {v}")
        
        if not os.path.isdir(v):
            raise ValueError(f"Path is not a directory: {v}")
        
        # Check if directory contains PDFs
        pdf_files = [f for f in os.listdir(v) if f.lower().endswith('.pdf')]
        if not pdf_files:
            raise ValueError(f"Directory contains no PDF files: {v}")
        
        return v
    
    @model_validator(mode='before')
    @classmethod
    def validate_paths(cls, data):
        """Ensure at least one path is provided."""
        if isinstance(data, dict):
            pdf_path = data.get('pdf_path')
            pdf_directory = data.get('pdf_directory')
            
            if pdf_path is None and pdf_directory is None:
                raise ValueError("Either pdf_path or pdf_directory must be provided")
        
        return data
    
    @field_validator('output_json')
    @classmethod
    def set_output_json_path(cls, v, info):
        """Set full path for output JSON file."""
        output_dir = info.data.get('output_dir', './outputs')
        return os.path.join(output_dir, v)
    
    def ensure_directories(self) -> None:
        """Create all necessary directories."""
        directories = [
            self.output_dir,
            self.image_processing.output_dir,
            self.image_processing.table_output_dir,
            self.image_processing.maybe_useful_dir,
            self.image_processing.junk_dir,
            os.path.dirname(self.chroma.persist_directory),
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    def get_pdf_paths(self) -> List[str]:
        """
        Get all PDF paths to process.
        
        Returns:
            List of PDF file paths.
        """
        pdf_paths = []
        
        # Add single PDF file if specified
        if self.pdf_path:
            pdf_paths.append(self.pdf_path)
        
        # Add PDFs from directory if specified
        if self.pdf_directory:
            from main import find_pdf_files
            directory_pdfs = find_pdf_files(
                self.pdf_directory, 
                recursive=self.recursive_search
            )
            pdf_paths.extend(directory_pdfs)
        
        return pdf_paths
    
    def is_batch_mode(self) -> bool:
        """
        Determine if we're in batch mode.
        
        Returns:
            True if processing multiple PDFs, False otherwise.
        """
        if self.batch_mode:
            return True
        
        # Auto-detect batch mode
        pdf_paths = self.get_pdf_paths()
        return len(pdf_paths) > 1
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "PipelineConfig":
        """
        Create configuration from YAML file.
        
        Args:
            yaml_path: Path to the YAML configuration file.
            
        Returns:
            PipelineConfig instance loaded from YAML.
            
        Raises:
            FileNotFoundError: If the YAML file doesn't exist.
            ValueError: If the YAML file is invalid.
        """
        yaml_file = Path(yaml_path)
        if not yaml_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
        
        try:
            with open(yaml_file, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
            
            # Validate required fields
            if 'pdf_path' not in config_data:
                raise ValueError("'pdf_path' is required in configuration file")
            
            return cls(**config_data)
            
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML file: {e}")
        except Exception as e:
            raise ValueError(f"Error loading configuration: {e}")
    
    def to_yaml(self, yaml_path: str) -> None:
        """
        Save configuration to YAML file.
        
        Args:
            yaml_path: Path where to save the YAML file.
        """
        try:
            # Convert to dict, excluding None values
            config_dict = self.dict(exclude_none=True)
            
            with open(yaml_path, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, indent=2, allow_unicode=True)
                
        except Exception as e:
            raise ValueError(f"Error saving configuration: {e}")
    
    class Config:
        """Pydantic configuration."""
        validate_assignment = True
        extra = "forbid"


def load_config_from_yaml(yaml_path: str) -> PipelineConfig:
    """
    Load configuration from YAML file.
    
    Args:
        yaml_path: Path to the YAML configuration file.
        
    Returns:
        PipelineConfig instance.
    """
    return PipelineConfig.from_yaml(yaml_path)


def create_config_template(yaml_path: str = "config_template.yaml") -> None:
    """
    Create a configuration template file.
    
    Args:
        yaml_path: Path where to save the template.
    """
    template_config = PipelineConfig(
        pdf_path="path/to/your/document.pdf",
        extract_mode="text_only",  # Default to text_only for safety
        output_dir="./outputs",
        llm=LLMConfig(
            model_name="gpt-4o",
            temperature=0.0,
            api_key="your_openai_api_key_here"  # Replace with your actual key
        ),
        chroma=ChromaConfig(
            persist_directory="./chroma_db",
            collection_name="multimodal_docs",
            embedding_model="text-embedding-3-small"
        ),
        image_processing=ImageProcessingConfig(
            output_dir="./figures",
            table_output_dir="./figures_table",
            maybe_useful_dir="./figures_maybe_useful",
            junk_dir="./figures_junk",
            tiny_resolution=(50, 50),
            tiny_filesize=10 * 1024,
            maybe_min_res=(50, 50),
            maybe_max_res=(200, 200),
            maybe_min_filesize=10 * 1024,
            maybe_max_filesize=80 * 1024,
            crop_padding_px=12,
            table_scale_factor=4.0
        ),
        pdf_extraction=PDFExtractionConfig(
            strategy="hi_res",
            chunking_strategy="by_title",
            max_characters=4000,
            new_after_n_chars=4000,
            combine_text_under_n_chars=2000
        ),
        output_json="preprocessed_docs.json"
    )
    
    template_config.to_yaml(yaml_path)
    print(f"Configuration template saved to: {yaml_path}")
