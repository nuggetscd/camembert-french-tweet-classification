# French Tweet Classification with CamemBERT

This project compares several approaches for classifying French political tweets into two classes: **EM** and **FN**. It was developed as an applied NLP course project and focuses on the comparison between classical machine learning, transformer fine-tuning, and LLM prompting.

## Highlights

- Fine-tuned **CamemBERT** for French tweet classification.
- Compared transformer fine-tuning with **Random Forest**, **SVM**, **MLP**, and **DeepSeek prompting**.
- Built a full experimental workflow: preprocessing, train/dev/test split, model training, evaluation, and result analysis.
- Best-performing experiment reached an F1 score of approximately **0.965**.
- Analyzed both technical performance and methodological limitations, including overfitting risk and prompt reliability.

## Repository Structure

```text
.
├── data/
│   └── sample_tweets.csv
├── notebooks/
│   ├── experience_1.ipynb
│   ├── experience_2.ipynb
│   ├── experience_3.ipynb
│   └── experience_4.ipynb
├── reports/
│   └── course_report.pdf
├── .gitignore
├── README.md
└── requirements.txt
```

## Experiments

| Notebook | Method | Description |
| --- | --- | --- |
| `experience_1.ipynb` | Classical ML baseline | Random Forest, SVM, and MLP baseline models |
| `experience_2.ipynb` | Feature engineering | SVM with additional linguistic and text features |
| `experience_3.ipynb` | CamemBERT fine-tuning | Transformer fine-tuning with Hugging Face and PyTorch |
| `experience_4.ipynb` | LLM prompting | DeepSeek API experiments with zero-shot and prompted classification |

## Main Result

The CamemBERT fine-tuning experiment achieved the strongest performance, with an F1 score of approximately **0.965**. It clearly outperformed traditional machine learning baselines and LLM zero-shot prompting in this small-scale French text classification setting.

## Data Note

The full tweet dataset is not redistributed in this repository. A small sample file is included only to show the expected data format.

Expected full dataset format:

```text
party,text
EM,"..."
FN,"..."
```

Some original notebooks may expect a file named `all_tweets.csv`. To reproduce the full experiments, place the full dataset in the project root or adapt the notebook path. The full original file contained additional metadata columns, but the core classification experiments mainly use the label and text fields.

## API Key Note

The DeepSeek prompting experiment reads the API key from an environment variable:

```bash
DEEPSEEK_API_KEY=your_api_key_here
```

No API key or `.env` file is included in this repository.

## Installation

```bash
pip install -r requirements.txt
```

For the CamemBERT experiment, a GPU or Apple Silicon MPS device is recommended. The original experiment was run on a Mac with Apple Silicon.

## Technologies

- Python
- pandas, NumPy, scikit-learn
- PyTorch
- Hugging Face Transformers
- CamemBERT
- DeepSeek API
- matplotlib

## Report

The full course report is available in `reports/course_report.pdf`.
