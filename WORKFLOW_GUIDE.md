# Multimodal RAG Pipeline - Workflow Configuration Guide

This guide explains how to configure and use the two different pipeline approaches for processing PDFs and generating embeddings.

## 🚀 Two Pipeline Approaches

### 1. **Direct Pipeline**: PDF → Extract → Embed → ChromaDB
**Best for**: Single PDFs, immediate processing, simple workflows

### 2. **Separate Processing**: PDF → Extract → Save Separately → Load → Embed → ChromaDB  
**Best for**: Multiple PDFs, large datasets, fault-tolerant processing

---

## 📋 Configuration Comparison

| Setting | Direct Pipeline | Separate Processing |
|---------|----------------|-------------------|
| `pdf_path` | ✅ Single PDF path | ❌ Set to `null` |
| `pdf_directory` | ❌ Set to `null` | ✅ Directory path |
| `batch_mode` | `false` | `true` |
| `pipeline.save_separate_pdfs` | `false` | `true` |
| `pipeline.generate_embeddings` | `true` | `false` |
| `pipeline.save_to_chroma` | `true` | `false` |

---

## 🔧 Configuration Files

### **Direct Pipeline Config** (`config_direct_pipeline.yaml`)

```yaml
# Core settings
pdf_path: "rough_data/2005.11401v4.pdf"  # Single PDF
pdf_directory: null
extract_mode: "text_only"

# ChromaDB
chroma:
  persist_directory: "./chroma_db_direct"
  collection_name: "multimodal_docs_direct"
  enable_batch_processing: true

# Pipeline
pipeline:
  save_separate_pdfs: false
  generate_embeddings: true
  save_to_chroma: true
```

### **Separate Processing Config** (`config_separate_processing.yaml`)

```yaml
# Core settings
pdf_path: null
pdf_directory: "rough_data"  # Multiple PDFs
extract_mode: "text_only"
batch_mode: true

# ChromaDB
chroma:
  persist_directory: "./chroma_db_separate"
  collection_name: "multimodal_docs_separate"
  enable_batch_processing: true

# Pipeline
pipeline:
  save_separate_pdfs: true
  pdf_results_dir: "outputs/pdf_results"
  generate_embeddings: false
  save_to_chroma: false
```

---

## 🎯 Usage Examples

### **Approach 1: Direct Pipeline**

**Step 1**: Use direct pipeline config
```bash
# Copy the direct pipeline config
cp config_direct_pipeline.yaml config.yaml

# Edit config.yaml with your settings
nano config.yaml
```

**Step 2**: Run the pipeline
```bash
# This will: Extract → Embed → Store in ChromaDB
python main.py
```

**Output**:
- `preprocessed_docs_direct.json` (combined results)
- `./chroma_db_direct/` (ChromaDB with embeddings)

### **Approach 2: Separate Processing**

**Step 1**: Extract PDFs separately
```bash
# Copy the separate processing config
cp config_separate_processing.yaml config.yaml

# Edit config.yaml with your settings
nano config.yaml

# Extract PDFs (saves individual results)
python main.py
```

**Step 2**: Generate embeddings from separate files
```bash
# Generate embeddings from saved PDF results
python process_embeddings_from_pdfs.py
```

**Output**:
- `outputs/pdf_results/` (individual PDF results)
- `./chroma_db_separate/` (ChromaDB with embeddings)

---

## 🔄 Workflow Steps

### **Direct Pipeline Workflow**:

```mermaid
graph LR
    A[PDF File] --> B[Extract Content]
    B --> C[Generate Embeddings]
    C --> D[Store in ChromaDB]
    D --> E[Complete]
```

**Commands**:
```bash
# 1. Configure
cp config_direct_pipeline.yaml config.yaml
# Edit config.yaml with your PDF path

# 2. Run (everything in one step)
python main.py
```

### **Separate Processing Workflow**:

```mermaid
graph LR
    A[PDF Directory] --> B[Extract & Save Separately]
    B --> C[Individual JSON Files]
    C --> D[Load & Batch]
    D --> E[Generate Embeddings]
    E --> F[Store in ChromaDB]
    F --> G[Complete]
```

**Commands**:
```bash
# 1. Configure for extraction
cp config_separate_processing.yaml config.yaml
# Edit config.yaml with your PDF directory

# 2. Extract PDFs (saves separately)
python main.py

# 3. Generate embeddings from saved files
python process_embeddings_from_pdfs.py
```

---

## 📁 File Structure After Processing

### **Direct Pipeline**:
```
project/
├── config.yaml
├── preprocessed_docs_direct.json
├── chroma_db_direct/
│   ├── chroma.sqlite3
│   └── ...
└── outputs/
    └── figures/
```

### **Separate Processing**:
```
project/
├── config.yaml
├── outputs/
│   ├── pdf_results/
│   │   ├── document1_20241218_143022.json
│   │   ├── document2_20241218_143025.json
│   │   └── ...
│   └── figures/
└── chroma_db_separate/
    ├── chroma.sqlite3
    └── ...
```

---

## ⚙️ Key Configuration Parameters

### **For Direct Pipeline**:
- `pdf_path`: Path to single PDF file
- `pipeline.generate_embeddings: true`
- `pipeline.save_to_chroma: true`

### **For Separate Processing**:
- `pdf_directory`: Directory containing PDFs
- `pipeline.save_separate_pdfs: true`
- `pipeline.generate_embeddings: false`
- `batch_processing.max_pdfs_per_batch: 10`

### **ChromaDB Settings** (Both approaches):
- `chroma.persist_directory`: Where to store ChromaDB
- `chroma.collection_name`: Collection name
- `chroma.max_tokens_per_batch: 300000`
- `chroma.enable_batch_processing: true`

---

## 🚨 Important Notes

### **Direct Pipeline**:
- ✅ Simple and fast for single PDFs
- ✅ Immediate embedding generation
- ❌ No fault tolerance (if embedding fails, extraction is lost)
- ❌ Not suitable for very large PDFs

### **Separate Processing**:
- ✅ Fault tolerant (extraction and embedding are separate)
- ✅ Suitable for large datasets
- ✅ Can resume embedding if it fails
- ✅ Better for multiple PDFs
- ❌ More complex workflow
- ❌ Requires more disk space

---

## 🔧 Customization Tips

### **For Large PDFs**:
```yaml
chroma:
  max_tokens_per_batch: 150000  # Reduce batch size
  enable_batch_processing: true
```

### **For Multiple PDFs**:
```yaml
batch_processing:
  max_pdfs_per_batch: 5  # Process fewer PDFs at once
  enable_parallel_processing: true  # Enable parallel processing
```

### **For Different Content Types**:
```yaml
extract_mode: "all"  # Extract text, tables, and images
# or
extract_mode: "tables_only"  # Only extract tables
```

---

## 🎯 Quick Start Commands

### **Single PDF Processing**:
```bash
# 1. Setup direct pipeline
cp config_direct_pipeline.yaml config.yaml
# Edit: Set pdf_path to your PDF file

# 2. Run
python main.py
```

### **Multiple PDF Processing**:
```bash
# 1. Setup separate processing
cp config_separate_processing.yaml config.yaml
# Edit: Set pdf_directory to your PDF folder

# 2. Extract
python main.py

# 3. Generate embeddings
python process_embeddings_from_pdfs.py
```

### **From Existing JSON**:
```bash
# If you already have preprocessed_docs.json
python embeddings_from_json.py
```

---

## ✅ Verification

After running either approach, verify your setup:

```bash
# Check ChromaDB collection
python test_chromadb_persistence.py

# Check extracted documents
ls -la outputs/
ls -la chroma_db*/
```

This should show your extracted documents and ChromaDB files!
