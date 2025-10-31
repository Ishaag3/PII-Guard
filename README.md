# PII-Guard — PII Masking Project

This project provides a complete pipeline for fine-tuning language models to detect and mask Personally Identifiable Information (PII) in text. Built using the Gemma model via the `unsloth` framework, this notebook demonstrates state-of-the-art techniques for privacy-preserving NLP.

The project uses supervised fine-tuning (SFT) on a curated PII masking dataset to train models that can identify sensitive information and generate masked versions of text across multiple languages (English, Hindi, Telugu).

## Contents

- `PII-Guard.ipynb` — main notebook (training pipeline, dataset preprocessing, trainer setup).

## Project Overview

The notebook demonstrates:
- Loading and preprocessing the AI4Privacy PII masking dataset (500k examples)
- Fine-tuning Gemma-3-1B with LoRA (Low-Rank Adaptation) for efficient training
- Multi-language support (English, Hindi, Telugu)
- Chat-based prompt formatting for improved model understanding
- Response-only training to focus learning on mask generation
- Model quantization (4-bit) for reduced memory footprint

## Quick links
- Open in Colab: the notebook contains a Colab badge at the top (the notebook is Colab-ready with GPU).

## Requirements (suggested)

- Python 3.9+ (3.10 recommended)
- A CUDA-capable GPU for training (for anything beyond tiny experiments)
- Disk: tens of GBs depending on model/data and whether you download checkpoints

Python packages used in the notebook (non-exhaustive):
- torch, torchvision, torchaudio
- xformers (optional, for memory-efficient attention)
- unsloth
- vllm
- datasets (Hugging Face)
- transformers
- trl
- pip3-autoremove (used in the notebook to clean pip installs)

You may prefer to create a virtual environment and install required packages with pip. Example (PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python -m pip install xformers unsloth vllm datasets transformers trl pip3-autoremove
```

Replace the CUDA wheel index with the appropriate one for your CUDA version.

## Getting Started

The notebook is organized into 7 logical steps with clear section headers. Run cells in order from Step 1 to Step 7.

### Option 1: Google Colab (Recommended for beginners)
1. Click the "Open in Colab" badge at the top of `PII-Guard.ipynb`
2. Ensure you have a GPU runtime enabled (Runtime → Change runtime type → GPU)
3. Run all cells sequentially from Step 1 through Step 7

### Option 2: Local Setup
1. Clone this repository
2. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python -m pip install xformers unsloth vllm datasets transformers trl pip3-autoremove
```

3. Open `PII-Guard.ipynb` in Jupyter Lab or VS Code
4. Run cells sequentially from Step 1 to Step 7

Note: Adjust the CUDA wheel index (`cu121`) to match your CUDA version.

## Notebook Structure

The notebook is divided into 7 clear steps:

1. **Install Dependencies** - Install PyTorch, Unsloth, and required packages
2. **Load Model and Tokenizer** - Download Gemma-3-1B and configure LoRA
3. **Load and Filter Dataset** - Download PII dataset, filter languages
4. **Preprocess Dataset** - Convert to chat format
5. **Create Trainer** - Set up SFTTrainer with configuration
6. **Configure & Train** - Apply response-only training and start training
7. **Save Model** - Save trained model locally or to Hugging Face Hub

Each step includes status messages to confirm successful completion.

## Training Configuration

The project uses the following optimized settings:
- **Model**: Gemma-3-1B-IT (instruction-tuned variant)
- **Quantization**: 4-bit for memory efficiency
- **LoRA Configuration**: r=8, alpha=8 for balanced performance
- **Batch Size**: 32 (training), 16 (validation)
- **Training Steps**: 1500 max steps with evaluation every 100 steps
- **Optimizer**: AdamW 8-bit with linear learning rate scheduler
- **Learning Rate**: 1e-4
- **Estimated Training Time**: 45-90 minutes on GPU (Colab T4/V100)

Note: The default max_steps=1500 provides a good balance between quality and training time. You can adjust this in Step 5: use 500 for quick tests, or 2000-4000 for production-quality models.

## Dataset

**Source**: [ai4privacy/open-pii-masking-500k-ai4privacy](https://huggingface.co/datasets/ai4privacy/open-pii-masking-500k-ai4privacy)

The dataset contains 500,000 examples of text with PII annotations. This project filters for:
- English (en)
- Hindi (hi)  
- Telugu (te)

Each example includes:
- Source text with PII
- Privacy mask annotations (entity type and value)
- Masked text output

## Model Output & Saving

After training, the model is saved locally to `masking-model/`. To push to Hugging Face Hub, uncomment the push lines in the notebook and add your HF token.

## Configuration Notes

- Hugging Face Token: Required for gated models or pushing to the Hub. Set token="hf_..." where indicated.
- GPU Requirements: Training requires a CUDA-capable GPU with at least 16GB VRAM (with 4-bit quantization). For larger batch sizes or full precision, 24GB+ recommended.
- Memory Optimization: The project uses 4-bit quantization, xformers, and LoRA to minimize memory usage while maintaining quality.

## Troubleshooting

**NameError: name 'trainer' is not defined**
- Cause: You ran Step 6 before Step 5 completed successfully, or cells were run out of order
- Solution: Restart the kernel and run all cells in order from Step 1 to Step 7. Ensure Step 5 completes without errors.

**Out of Memory Errors**
- Reduce `per_device_train_batch_size` (try 16 or 8)
- Enable gradient accumulation
- Ensure 4-bit quantization is enabled
- Use xformers for memory-efficient attention

**Slow Package Installation**
- Verify pip is using the correct PyTorch index-url for your CUDA version
- Consider using conda for PyTorch installation

**Dataset Loading Issues**
- Check your internet connection
- Verify the dataset ID is correct
- Try loading a smaller split first for testing

**CUDA Version Mismatch**
- Update the `--index-url` parameter to match your installed CUDA version (cu118, cu121, etc.)
- Check with: `nvidia-smi` (shows CUDA version)
<!-- 
## Future Enhancements

- Add requirements.txt with pinned package versions
- Create standalone inference script for testing trained models
- Expand language support beyond English, Hindi, Telugu
- Add evaluation metrics (F1, precision, recall for PII detection)
- Implement streaming dataset loading for larger training runs
- Add model performance benchmarks -->

<!-- ## Contributing

Contributions are welcome! Areas for improvement:
- Additional language support
- Performance optimizations
- Evaluation and testing scripts
- Documentation improvements

Please open an issue or pull request to contribute. -->

<!-- ## License

This project is licensed under the MIT License - feel free to use and modify for your own projects. -->

## Acknowledgments

- Unsloth: For the efficient fine-tuning framework
- AI4Privacy: For the comprehensive PII masking dataset
- Google: For the Gemma model architecture
- Hugging Face: For transformers, datasets, and model hosting infrastructure

<!-- ---

Project Status: Active development  
Last Updated: November 2025 -->
