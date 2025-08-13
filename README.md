# Multi-Modal RAG Pipeline

A comprehensive pipeline for extracting, processing, and embedding multimodal content from PDF documents including text, tables, and images.

## Features

- **Multi-modal extraction**: Extract text, tables, and images from PDFs
- **Flexible extraction modes**: Choose between text-only, tables-only, images-only, or all content
- **Intelligent processing**: Advanced table and image processing with quality filtering
- **Embedding generation**: Generate embeddings for extracted content
- **ChromaDB integration**: Store and query processed documents
- **Batch processing**: Handle large document collections efficiently
- **Configurable workflow**: Multiple processing strategies via YAML configuration

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure the pipeline**:
   ```bash
   # Copy the template and configure
   cp config_template.yaml config.yaml
   
   # Edit config.yaml with your settings
   pdf_path: "path/to/your/document.pdf"
   extract_mode: "text_only"  # or "tables_only", "images_only", "all"
   
   # Set your OpenAI API key (or use environment variable)
   llm:
     api_key: "your_openai_api_key_here"
   ```
   
   **⚠️ Security Note**: The `config.yaml` file is gitignored to protect your API key. Use `config_template.yaml` as a starting point.

3. **Run the pipeline**:
   ```bash
   python main.py
   ```

## Configuration

The pipeline supports multiple extraction modes:
- `text_only`: Extract only text content
- `tables_only`: Extract and process only tables
- `images_only`: Extract and process only images
- `all`: Extract and process everything

## Project Structure

```
├── main.py                 # Main pipeline orchestration
├── config.py              # Configuration management
├── extract.py             # PDF content extraction
├── process_tables.py      # Table processing and analysis
├── process_images.py      # Image processing and filtering
├── storage.py             # Data storage and validation
├── embeddings.py          # Embedding generation and ChromaDB
├── batch_processor.py     # Batch processing utilities
├── utils.py               # Utility functions
├── config.yaml            # Main configuration file
└── requirements.txt       # Python dependencies
```

## Workflows

- **Single PDF**: PDF → Extract → Chunk → Save JSON → Optional ChromaDB
- **Multiple PDFs**: PDFs → Extract Each → Save Separate JSONs → Combine with Separators → Optional ChromaDB
- **ChromaDB Ingestion**: Load JSON → Convert to LangChain → Generate Embeddings → Store in ChromaDB

## License

MIT License
