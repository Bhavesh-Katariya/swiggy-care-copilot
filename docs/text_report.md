# Ticket Text Classification Report

## 1. Text Cleaning and Preprocessing (`src/text.py`)

### Five Original vs. Cleaned & Preprocessed Tickets

| Ticket ID | Original Text | `clean_text` Output | `preprocess` Output |
| --- | --- | --- | --- |
| `T0545` | I was promised a refund but nothing has come back to my account, very disappointed!!! | `['i', 'was', 'promised', 'a', 'refund', 'but', 'nothing', 'has', 'come', 'back', 'to', 'my', 'account', 'very', 'disappointed']` | `['promis', 'refund', 'come', 'account', 'disappoint']` |
| `T0261` | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | `['incomplete', 'order', 'delivered', 'the', 'raita', 'is', 'absent']` | `['incomplete', 'order', 'deliver', 'raita', 'absent']` |
| `T0814` | kyc verification is stuck and I cannot continue @support #worstservice | `['kyc', 'verification', 'is', 'stuck', 'and', 'i', 'cannot', 'continue']` | `['kyc', 'verification', 'stuck', 'continue']` |
| `T0542` | how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | `['how', 'many', 'more', 'days', 'will', 'the', 'refund', 'take', 'to', 'reflect', 'also', 'why', 'is', 'my', 'dinner', 'so', 'delayed', 'please', 'help']` | `['day', 'refund', 'reflect', 'dinner', 'delay', 'help']` |
| `T0555` | where is my refund, it has been 4 days since the cancellation | `['where', 'is', 'my', 'refund', 'it', 'has', 'been', 'days', 'since', 'the', 'cancellation']` | `['refund', 'day', 'cancellation']` |

### Stemming vs. Lemmatization (Chosen: Stemming)

Three corpus words where stemming differs from lemmatization:

| Corpus Word | Stemming Result (Chosen) | Lemmatization Result |
| --- | --- | --- |
| `freezing` | `freez` | `freeze` |
| `arrived` | `arriv` | `arrive` |
| `increasing` | `increas` | `increase` |

**Why stemming suits a care-routing task:** Stemming uses fast, simple suffix rules with no external dictionary to group inflected complaint words (such as `delayed`/`delay`, `crashes`/`crash`, and `refunds`/`refund`) under a common root. Even when a stem is not a dictionary word (like `freez`), it collapses variants consistently to reduce vocabulary size and give a routing classifier stronger keyword counts.

## 2. Bag of Words and TF-IDF

Built Bag-of-Words (`CountVectorizer`) and TF-IDF (`TfidfVectorizer`) matrices over all `900` preprocessed tickets:

| Matrix | Vocabulary Size | Shape | Zero Cells (%) |
| --- | ---: | --- | ---: |
| Bag of Words (`CountVectorizer`) | 174 | (900, 174) | 96.21% |
| TF-IDF (`TfidfVectorizer`) | 174 | (900, 174) | 96.21% |

### Manual TF-IDF Calculation (`tfidf_manual`)

Chosen ticket: **`T0545`** (`doc_index = 0`): `"I was promised a refund but nothing has come back to my account, very disappointed!!!"`  
Preprocessed tokens: `['promis', 'refund', 'come', 'account', 'disappoint']` (`5` terms total)

Step-by-step arithmetic for term **`refund`**:
- **Term frequency (`TF`):** `count("refund") / total_terms = 1 / 5 = 0.200000`
- **Inverse document frequency (`IDF`):** `ln(total_docs / docs_with_term) = ln(900 / 129) = ln(6.976744) = 1.942582`
- **TF-IDF (`TF × IDF`):** `0.200000 × 1.942582 = 0.388516` (`tfidf_manual(corpus, 0, "refund") = 0.388516`)

Five highest-scoring terms in ticket `T0545` under `tfidf_manual`:

| Rank | Term | `tfidf_manual` Score |
| ---: | --- | ---: |
| 1 | `come` | 0.716704 |
| 2 | `promis` | 0.562682 |
| 3 | `account` | 0.522548 |
| 4 | `disappoint` | 0.507943 |
| 5 | `refund` | 0.388516 |

## 3. Class Balance

| Category | Ticket Count |
| --- | ---: |
| `app_or_account` | 150 |
| `food_quality` | 150 |
| `late_delivery` | 150 |
| `payment_failure` | 150 |
| `refund_status` | 150 |
| `wrong_or_missing_item` | 150 |
| **Total** | **900** |

## 4. Classifier 1: TF-IDF + Logistic Regression

Split `tickets.csv` (`900` rows) into `80%` train (`720` tickets, `120` per class) and `20%` test (`180` tickets, `30` per class) with `random_state=42` stratified on `category`. Fitted `TfidfVectorizer` on the training tickets only and trained `LogisticRegression(random_state=42, max_iter=1000)`. Saved pipeline to `models/ticket_tfidf_v1.pkl`.

- **Test Macro-F1:** **`0.9500`** (Accuracy: `0.9500`)

### Per-Class Test Metrics (Classifier 1)

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `app_or_account` | 0.9032 | 0.9333 | 0.9180 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 0.9355 | 0.9667 | 0.9508 | 30 |
| `payment_failure` | 0.9375 | 1.0000 | 0.9677 | 30 |
| `refund_status` | 1.0000 | 0.9000 | 0.9474 | 30 |
| `wrong_or_missing_item` | 0.9355 | 0.9667 | 0.9508 | 30 |
| **Macro Avg** | **0.9519** | **0.9500** | **0.9500** | **180** |

### 6 × 6 Confusion Matrix (Rows = True, Columns = Predicted)

| True \ Predicted | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` | Row Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `app_or_account` | 28 | 0 | 1 | 1 | 0 | 0 | 30 |
| `food_quality` | 1 | 28 | 0 | 0 | 0 | 1 | 30 |
| `late_delivery` | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| `refund_status` | 1 | 0 | 0 | 1 | 27 | 1 | 30 |
| `wrong_or_missing_item` | 0 | 0 | 1 | 0 | 0 | 29 | 30 |
