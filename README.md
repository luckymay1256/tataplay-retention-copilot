# Tata Play Subscriber Retention & Support Copilot

## Overview

The Tata Play Subscriber Retention & Support Copilot is a data-driven application designed to support subscriber retention and improve customer service operations. It combines data preparation, SQL analysis, machine learning, subscriber segmentation, revenue-risk estimation, ticket processing, and Retrieval-Augmented Generation (RAG).

The project uses subscriber, recharge, plan, support-ticket, and policy data to identify subscribers who may be at risk of churning and provide policy-based retention recommendations.

### Project Objectives

- Prepare and analyse subscriber and recharge data using Python and SQL.
- Develop a churn prediction model that considers the business cost of missed churners and unnecessary retention offers.
- Segment subscribers based on their usage, tenure, and recharge behaviour.
- Estimate future recharge revenue and prioritise subscribers based on revenue at risk.
- Classify support tickets and extract structured information using an LLM.
- Build a policy-grounded RAG system and generate subscriber-specific retention briefs.

### Technology Stack

- **Programming Language:** Python 3.12
- **Data Processing:** Pandas, NumPy
- **Database:** SQLite
- **Machine Learning:** Scikit-learn
- **Model Persistence:** Joblib
- **LLM Integration:** LangChain Core, Requests
- **Structured Extraction:** Pydantic
- **Vector Database:** ChromaDB
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Development Environment:** VS Code

## Reproduce

### 1. Requirements

Install Python 3.12 and create a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

### 2. Generate the Data

Run the provided data-generation script:

```bash
python generate_data.py
```

This generates the synthetic subscriber, recharge, ticket, and policy data used throughout the project.

### 3. Run the Project

The project is organised into four parts:

- **Part A:** Data preparation and SQL analysis.
- **Part B:** Churn prediction.
- **Part C:** Subscriber segmentation and revenue-risk estimation.
- **Part D:** Support Copilot, ticket processing, and policy-based RAG.

Run the Python scripts from the project root directory. The generated datasets, trained models, and evaluation results are stored in the `data/` and `outputs/` directories.

For Part D, run:

```bash
python src/llm_client.py
python src/ticket_classifier.py
python src/ticket_extractor.py
python src/policy_rag.py
python src/copilot.py
```

The RAG script evaluates the original retrieval pipeline, keyword baseline, and smaller-chunk experiment.

## Part A – Data Preparation and SQL Analysis

### Data Preparation

The raw datasets were inspected, cleaned, and prepared for further analysis.

The prepared datasets contain:

| Dataset | Records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Support Tickets | 150 |
| Plans | 6 |

Data preparation included checking missing values, removing duplicate records where applicable, validating data types, and preparing consistent datasets for analysis.

### Database Creation

SQLite was used to create a relational database containing subscriber, recharge, and plan information.

The database supports queries for analysing subscriber activity, recharge behaviour, plan information, and customer support patterns.

The SQL queries are available in `sql/queries.sql`.

## Part B – Churn Prediction You Can Trust

### Objective

The objective of this part was to develop a churn prediction model that identifies subscribers who are likely to discontinue their subscriptions while considering the financial consequences of prediction errors.

### Feature Engineering

The modelling dataset was created using subscriber and recharge information up to 31 March 2026.

The model used 16 features:

**Numerical features:**
- Tenure
- Age
- Add-on count
- Monthly recharge amount
- Weekly viewing hours
- HD viewing hours
- Sports viewing hours
- Number of channels watched
- Support calls in the previous 90 days
- Successful recharges in the previous six months
- Failed recharges in the previous six months
- Recharge recency

**Categorical features:**
- City
- Plan ID
- Payment mode
- Auto-renew status

Two leakage-prone features, `closure_request_logged` and `next_cycle_recharge_inr`, were excluded from the final churn model.

### Data Splitting and Preprocessing

The dataset was divided into training, validation, and testing sets using stratified splitting:

| Dataset | Records |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Testing | 480 |

Numerical features were processed using median imputation and standardisation. Categorical features were processed using most-frequent imputation and one-hot encoding.

Preprocessing was fitted using training data to prevent information leakage.

### Model Development

The following models were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

Hyperparameter tuning was performed using five-fold stratified cross-validation. Threshold optimisation was carried out using the validation set and a business cost function.

The business costs were defined as:

- Missed churner: INR 1,200
- Unnecessary retention offer: INR 300

### Final Model Results

The Random Forest model was selected using validation-set business cost.

| Metric | Test Result |
|---|---:|
| Accuracy | 80.21% |
| Precision | 52.86% |
| Recall | 71.84% |
| F1-score | 60.91% |
| Decision threshold | 0.30 |
| Total business cost | INR 54,600 |

The test-set cost of INR 54,600 was approximately 55.8% lower than the INR 123,600 cost of taking no retention action.

The model achieved a recall of 71.84%, indicating that it identified a substantial proportion of actual churners.

### Model Interpretation

The most influential Random Forest features included:

1. Support calls in the previous 90 days.
2. Recharge recency.
3. Subscriber tenure.
4. Successful recharges in the previous six months.
5. HD viewing hours.

The trained model was saved as `outputs/churn_model.joblib`, and test-set predictions were saved in `outputs/test_scores.csv`.

## Part C – Subscriber Segmentation and Revenue Risk

### 1. Subscriber Segmentation

K-Means clustering was used to group subscribers based on:

- Subscriber tenure
- Weekly viewing hours
- Monthly recharge amount

The features were standardised before clustering. Different values of K were evaluated using inertia and silhouette scores.

The final number of clusters was selected as **K = 3**, considering the silhouette scores among the shortlisted values and business interpretability.

### Segment Profiles

| Segment | Subscribers | Average Tenure (Months) | Weekly Viewing Hours | Monthly Recharge (INR) | Churn Rate |
|---|---:|---:|---:|---:|---:|
| Premium Highly Engaged Subscribers | 651 | 34.19 | 31.73 | 872.60 | 11.1% |
| Established Moderate-Usage Subscribers | 717 | 32.42 | 13.36 | 404.24 | 16.0% |
| Newer At-Risk Subscribers | 1,032 | 8.15 | 13.40 | 464.75 | 31.7% |

### Business Recommendations

- **Premium Highly Engaged Subscribers:** Provide loyalty rewards, premium add-ons, and renewal benefits.
- **Established Moderate-Usage Subscribers:** Recommend personalised content and suitable subscription plans.
- **Newer At-Risk Subscribers:** Provide onboarding assistance, retention offers, and proactive customer support.

The segmentation results were saved in `outputs/segments.csv`, and the trained clustering model was saved as `outputs/kmeans_model.joblib`.

### 2. Correlation Analysis

Correlation analysis was performed on viewing-related variables.

Five pairs of variables showed correlation values greater than 0.90. The strongest correlation was between total viewing hours and HD viewing hours, at approximately 0.979.

This analysis helped identify highly related features and understand potential multicollinearity.

### 3. Future Recharge Prediction

Linear Regression, Ridge Regression, and Lasso Regression were evaluated to estimate the next-cycle recharge amount.

Only subscribers who had not churned were used for training.

| Model | Test R² | MAE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.9930 | 20.16 | 24.70 |
| Ridge Regression | 0.9930 | 20.16 | 24.70 |
| Lasso Regression | 0.9930 | 20.11 | 24.65 |

Lasso Regression achieved the lowest test MAE and RMSE among the three models.

A stability experiment also showed that Ridge Regression had a lower coefficient variation than ordinary Linear Regression when trained on different samples.

### 4. Revenue at Risk

The churn probabilities from Part B were combined with predicted next-cycle recharge amounts to estimate revenue at risk.

The calculation used:

**Revenue at Risk = Churn Probability × Predicted Next-Cycle Recharge**

The top 15 subscribers were ranked based on estimated revenue at risk.

- Total estimated revenue at risk among the top 15: INR 8,689.90.
- Actual churners among the top 15: 12.

The resulting priority list was saved as `outputs/retention_priority.csv`.

**Note:** These subscribers belong to the Part B test set, whose actual outcomes are already known. This output demonstrates the prioritisation approach and should not be interpreted as a forward-looking evaluation.

## Part D – Support Copilot

### 1. Reliable LLM Client

A reusable LLM client was implemented in `src/llm_client.py`.

The client supports:

- API request construction and response handling.
- Authentication and error handling.
- Retry logic for HTTP 429 rate-limit responses.
- Exponential backoff.
- Token-limit warning handling.
- Mock and live LLM configurations.

The mock client was tested with 30 successful requests. Three rate-limit responses were recovered through retries, resulting in 33 total API requests.

Additional tests covered missing authentication, incorrect endpoints, and response truncation.

Live mode uses environment variables for API configuration rather than storing API keys in source code.

### 2. Support Ticket Classification

Support tickets were classified into four categories:

- Billing
- Signal
- Plan Change
- Cancellation

Three prompting approaches were evaluated on 146 readable tickets.

| Prompting Approach | Correct Predictions | Accuracy |
|---|---:|---:|
| Weak Prompt | 0/146 | 0% |
| Zero-Shot Prompt | 123/146 | 84.25% |
| Few-Shot Prompt | 142/146 | 97.26% |

Few-shot prompting achieved the highest classification accuracy.

The remaining errors mainly involved tickets containing multiple intents or negation. These cases highlight the importance of including representative examples in prompts.

Results were saved in `outputs/ticket_classification.csv`.

### 3. Structured Ticket Extraction

Pydantic was used to extract structured information from support tickets.

The extraction schema included:

- Subscriber ID
- Ticket category
- Urgency level
- Refund requirement

Validation rules restricted the category to the permitted labels and urgency to values between 1 and 5.

Results from 150 tickets:

| Result | Count |
|---|---:|
| Total tickets | 150 |
| Successful extractions | 146 |
| Successful on first attempt | 118 |
| Successful after retry | 28 |
| Manual review required | 4 |
| Tickets marked as requiring a refund | 31 |
| Missing subscriber IDs | 75 |

Invalid JSON responses and schema-validation errors were handled using retry logic. Records that remained invalid were marked for manual review.

Results were saved in `outputs/ticket_extractions.jsonl`.

### 4. Retrieval-Augmented Generation (RAG)

A policy-based RAG system was developed using ChromaDB and Sentence Transformers.

The five policy documents were divided into overlapping chunks and converted into vector embeddings using `all-MiniLM-L6-v2`.

The system retrieves relevant policy information and provides answers using the retrieved context. If the similarity score is below the configured threshold of 0.32, it returns:

"I don't have enough information to answer that."

#### Original RAG Evaluation

The original configuration used:

- Chunk size: 400 characters
- Overlap: 60 characters
- Total chunks: 13

Results:

| Evaluation Metric | Result |
|---|---:|
| Total questions | 16 |
| Answerable questions | 12 |
| Correct top-1 retrieval | 12/12 |
| Correct top-3 retrieval | 12/12 |
| Grounded answers containing expected facts | 12/12 |
| Correct fallback responses | 4/4 |

The average similarity score for answerable questions was 0.5135.

An ungrounded-answer experiment was also conducted. Without the retrieved policy context and grounding instructions, the mock LLM generated confident but unsupported answers for all 16 questions. This demonstrates the importance of grounding responses in approved policy documents.

#### Keyword Baseline

A keyword-based retrieval baseline was implemented using shared word counts between questions and policy documents. Stop words were excluded, and alphabetical ordering was used to resolve ties.

| Metric | Result |
|---|---:|
| Answerable questions | 12 |
| Correct predictions | 9 |
| Accuracy | 75% |

The original RAG retrieval approach outperformed the keyword baseline on this evaluation set.

#### Chunk-Size Sensitivity Experiment

A second experiment used smaller chunks:

- Chunk size: 200 characters
- Overlap: 30 characters
- Total chunks: 25

Results:

| Evaluation Metric | Result |
|---|---:|
| Answerable questions | 12 |
| Correct top-3 retrieval | 12/12 |
| Grounded answers containing expected facts | 8/12 |
| Correct fallback responses | 3/4 |

Although smaller chunks retrieved the correct policy in the top three results for all answerable questions, the number of generated answers containing the expected facts decreased.

One unanswerable question about student discounts retrieved unrelated retention-offer information because of semantic overlap with the word "discount". Its similarity score exceeded the configured threshold, resulting in a false-positive answer.

This experiment demonstrates that smaller chunks can improve retrieval coverage but may also increase irrelevant matches. Similarity thresholds and retrieval quality therefore need to be evaluated together.

Evaluation results were saved in:

- `outputs/rag_eval.csv`
- `outputs/keyword_baseline_eval.csv`
- `outputs/chunk_size_sensitivity.csv`

### 5. Subscriber Retention Copilot

The final Retention Copilot combines the churn model, subscriber features, segmentation results, and policy retrieval system.

For each selected subscriber, the system:

1. Retrieves subscriber and recharge information from SQLite.
2. Reconstructs the required churn features.
3. Loads the saved churn model and calculates churn probability.
4. Assigns a risk band.
5. Retrieves relevant retention-offer policy information.
6. Generates a structured retention brief.
7. Validates the output using Pydantic.
8. Saves the result as JSONL.

The risk bands were defined as:

- **High:** Churn probability greater than or equal to 0.40.
- **Medium:** Churn probability greater than or equal to 0.20 and below 0.40.
- **Low:** Churn probability below 0.20.

The generated retention brief includes:

- Subscriber ID
- Risk band
- Recommended action
- Policy source

#### Retention Copilot Results

The system generated valid retention briefs for all 15 selected subscribers.

| Result | Count |
|---|---:|
| Valid retention briefs | 15 |
| High-risk subscribers | 13 |
| Medium-risk subscribers | 2 |
| Low-risk subscribers | 0 |

Recommended actions:

| Recommended Action | Count |
|---|---:|
| Auto-renew setup call | 4 |
| Loyalty discount | 4 |
| Free add-on pack | 5 |
| No retention offer | 2 |

All 15 generated briefs referenced `retention_offers_policy.txt` as their policy source.

The final results were saved in `outputs/retention_briefs.jsonl`.

## Limitations and Next Steps

### Limitations

1. **Synthetic Data:** The project uses synthetic subscriber and support-ticket data. Results may differ when applied to real-world customer data.
2. **Churn Model Generalisation:** The model was evaluated using a specific train-validation-test split. Performance should be monitored on new subscriber data.
3. **Revenue Estimation:** Future recharge predictions are estimates and may not represent actual subscriber spending.
4. **Test-Set Prioritisation:** The retention priority list uses subscribers from the test set and demonstrates the ranking methodology rather than prospective retention performance.
5. **Mock LLM:** Most LLM experiments use the provided mock service. A production deployment would require testing with a real LLM provider.
6. **RAG Retrieval:** Smaller chunks produced some false-positive retrievals. The similarity threshold needs further calibration using a larger and more diverse evaluation set.
7. **Human Review:** Low-confidence ticket extractions and uncertain retention recommendations should be reviewed by support personnel.

### Next Steps

- Evaluate the churn model using new and larger real-world datasets.
- Monitor model performance and retrain when subscriber behaviour changes.
- Improve feature engineering and investigate additional behavioural signals.
- Calibrate churn thresholds using updated business costs.
- Improve RAG retrieval through better chunking, metadata filtering, and threshold evaluation.
- Expand policy documents and evaluation questions.
- Test the Copilot with a real LLM service.
- Introduce human approval before retention offers are communicated to subscribers.
- Integrate the system with customer-support and subscriber-management platforms.

The project demonstrates how data analytics, machine learning, LLM-based processing, and policy-grounded retrieval can be combined to support subscriber retention and customer service operations.