# Customer Review Analytics & GenAI Assistant

An end-to-end customer feedback analysis project combining natural language processing (NLP), customer review segmentation, machine learning and Generative AI to identify customer concerns, prioritize support attention and generate response drafts for human review.

## Business Objectives

- Understand customer sentiment and recurring product complaints beyond star ratings.
- Compare Positive, Neutral and Negative review segments to identify which require immediate attention.
- Build an interactive review assistant that predicts sentiment, estimates urgency, extracts themes and drafts support responses.

## Dataset

The supplied SQLite database (`reviews.db`) contains 3,000 customer reviews in the `customer_reviews` table.

| Column | Description |
| --- | --- |
| `rating` | Product rating on a scale of 1–5 |
| `review_title` | Review headline |
| `review_text` | Written customer feedback |

The original database is not included because redistribution permission has not been established. To reproduce the analysis, obtain an authorized copy of the database with the same schema. Each milestone loads the original database independently and applies its own processing.

## Project Milestones

### 1. Review Understanding & Insight Generation

- Data validation, duplicate removal and exploratory data analysis.
- Text preprocessing with NLTK, VADER sentiment analysis and rating-versus-text comparison.
- TF-IDF keyword extraction and Non-negative Matrix Factorization (NMF) to extract five themes from negative reviews.
- Rule-based detection of serious-issue signals and emotional language.
- Matplotlib and Seaborn visualizations, followed by Gemini-generated summaries grounded in the computed results.

**Results:**

| Metric | Result |
| --- | ---: |
| Reviews after duplicate removal | 2,936 |
| Average rating | 3.01 / 5 |
| Positive text sentiment | 1,864 (63.49%) |
| Neutral text sentiment | 15 (0.51%) |
| Negative text sentiment | 1,057 (36.00%) |
| Rating–text sentiment mismatches | 1,011 (34.43%) |
| Reviews flagged by serious-issue rules | 841 |

Product defects were the most frequent issue category (613 flagged reviews), followed by customer support (322), refund/replacement (320) and safety-related signals (12). Categories can overlap, and keyword matches are not independently verified complaints.

### 2. Customer Segment Comparison & Prioritization

- Rating-based segmentation: Positive (4–5), Neutral (3), Negative (1–2).
- Review length, normalized rating-based sentiment and heuristic urgency scoring using complaint keywords and exclamation intensity.
- Keyword frequency, CountVectorizer, cosine similarity and dominant unigram/bigram extraction.
- Comparative charts and Gemini-generated business interpretation.

| Segment | Reviews | Avg. sentiment | Avg. urgency | Avg. words |
| --- | ---: | ---: | ---: | ---: |
| Positive | 1,000 | 0.766 | 0.185 | 24.350 |
| Neutral | 1,000 | 0.000 | 0.262 | 21.140 |
| Negative | 1,000 | -0.746 | 0.615 | 22.269 |

The Negative segment has the highest average urgency and includes 227 occurrences of `refund`, 197 of `broken` and 107 of `support`. It is the primary segment for support attention under the implemented scoring method.

### 3. GenAI-Powered Review Assistant

- Combine review titles and text, derive sentiment labels from ratings and remove duplicate combined texts.
- Train a TF-IDF and Multinomial Naive Bayes classification pipeline using a stratified 80/20 train–test split.
- Save and reload the trained pipeline using Pickle.
- Estimate urgency using predicted sentiment, complaint keywords and exclamation intensity; extract predefined themes.
- Generate Gemini-powered support response drafts with instructions against unsupported promises and fabricated details.
- Provide a Gradio interface for entering reviews and displaying sentiment, urgency, themes and draft responses.

| Model evaluation | Result |
| --- | ---: |
| Reviews after text deduplication | 2,915 |
| Training samples | 2,332 |
| Test samples | 583 |
| Test accuracy | 100% |
| Macro F1-score | 1.00 |

These scores are reported from the supplied dataset and split only. They do not establish real-world generalization or production readiness.

## Technologies

Python · Pandas · NumPy · SQLite · NLTK · Scikit-learn · Matplotlib · Seaborn · Google Gen AI SDK (Gemini) · Gradio · Google Colab

## Repository Structure

```text
Customer-Review-Analytics-GenAI/
├── notebooks/
│   ├── 01_review_insights.ipynb
│   ├── 02_segment_comparison.ipynb
│   └── 03_genai_review_assistant.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run

1. Clone or download this repository and open the notebooks in Google Colab.
2. Install the dependencies from `requirements.txt` if needed (`pip install -r requirements.txt` from a directory containing the file). The notebooks also contain installation cells and NLTK resource downloads.
3. Obtain an authorized `reviews.db` file and upload it to the Colab runtime when prompted.
4. Add your own Gemini API key to Colab Secrets under `GEMINI_API_KEY` and enable notebook access. Never commit the key to GitHub. Gemini calls may incur usage charges and send supplied review information to an external API.
5. Run the notebook cells in order. Run Milestone 3 to train the model and launch the Gradio assistant. No permanent hosted deployment is provided.

## Application Demonstration

The GenAI-powered review assistant provides an interactive
Gradio interface for sentiment prediction, urgency scoring,
theme extraction, and AI-generated customer support drafts
for human review.

### Review Assistant Interface
<img width="1611" height="537" alt="Screenshot 2026-08-31 150719" src="https://github.com/user-attachments/assets/6e2717b1-2d84-4425-9093-6b74ab598e29" />


### Positive Review Analysis
<img width="1288" height="480" alt="Screenshot 2026-08-31 152002" src="https://github.com/user-attachments/assets/41e64e20-c24f-4771-b045-b22f018fd620" />


### Neutral Review Analysis
<img width="1278" height="511" alt="Screenshot 2026-08-31 151854" src="https://github.com/user-attachments/assets/28055bd9-8145-4e38-8124-3feeb2e61ee2" />


### Negative Review Analysis
<img width="1296" height="527" alt="Screenshot 2026-08-31 152112" src="https://github.com/user-attachments/assets/bba8dcaf-632d-4ce7-a84a-46f4366b8f67" />


## Limitations

- Milestone 1 uses text-based VADER sentiment, whereas Milestone 2 uses rating-based segments and Milestone 3 predicts rating-derived labels. Their results are not directly interchangeable.
- Duplicate handling differs between milestones; Milestone 2 uses all 3,000 original reviews.
- Urgency scores and issue detection are rule-based signals, not calibrated probabilities or verified complaint severity. Negative sentiment is itself an input to urgency, so higher urgency is partly expected by design.
- The perfect test score requires further evaluation using independent reviews and checks for near-duplicate or templated text before real-world use.
- GenAI-generated drafts require human review before being sent to customers. Do not submit sensitive customer information to external services without authorization.

## Business Value

This project demonstrates a workflow for converting unstructured customer feedback into interpretable insights, identifying support priorities and assisting agents with consistent response drafts. It is a notebook-based analytical prototype rather than a production customer-support system.
