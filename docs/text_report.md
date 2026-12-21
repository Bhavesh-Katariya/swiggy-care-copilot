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

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch Neural Network

Encoded the lightly cleaned (`clean_text`, not stemmed) tickets using `all-MiniLM-L6-v2` (asserted `384` columns on both train `720 × 384` and test `180 × 384` matrices) with the same 80/20 stratified split (`random_state=42`).

- **Architecture:** `nn.Linear(384, 64) -> nn.ReLU() -> nn.Dropout(0.3) -> nn.Linear(64, 6)`
- **Loss & Optimizer:** `nn.CrossEntropyLoss()` on raw logits and integer class indices; `torch.optim.Adam` with learning rate **`0.001`**
- **Epochs & Loop:** `100` epochs running `zero_grad() -> forward -> loss -> backward() -> step()` in that order
- **Regularization (`Dropout(0.3)`):** Randomly drops `30%` of hidden activations during training so the network does not rely on memorizing specific training tickets (`720` rows)
- **Weights saved to:** `models/ticket_mlp_v1.pt`

### Training Loss Every 10 Epochs

| Epoch | Training Loss |
| ---: | ---: |
| 10 | 1.7293 |
| 20 | 1.6206 |
| 30 | 1.4782 |
| 40 | 1.3061 |
| 50 | 1.1211 |
| 60 | 0.9432 |
| 70 | 0.7737 |
| 80 | 0.6336 |
| 90 | 0.5226 |
| 100 | 0.4280 |

### Test-Set Evaluation (`mlp.eval()` + `torch.no_grad()`)

- **Train Macro-F1:** `0.9458` | **Test Macro-F1:** **`0.9389`** (Accuracy: `0.9389`)

Training loss decreases steadily from `1.7293` at epoch 10 to `0.4280` at epoch 100 without collapsing near zero, showing the network is learning smooth decision boundaries rather than memorizing noise. In evaluation mode, train macro-F1 (`0.9458`) and test macro-F1 (`0.9389`) differ by only `0.0069`, confirming that `Dropout(0.3)` kept overfitting minimal.

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `app_or_account` | 0.8788 | 0.9667 | 0.9206 | 30 |
| `food_quality` | 1.0000 | 0.8667 | 0.9286 | 30 |
| `late_delivery` | 0.9655 | 0.9333 | 0.9492 | 30 |
| `payment_failure` | 0.9677 | 1.0000 | 0.9836 | 30 |
| `refund_status` | 0.9032 | 0.9333 | 0.9180 | 30 |
| `wrong_or_missing_item` | 0.9333 | 0.9333 | 0.9333 | 30 |
| **Macro Avg** | **0.9414** | **0.9389** | **0.9389** | **180** |

### 6 × 6 Confusion Matrix (Classifier 2, Rows = True, Columns = Predicted)

| True \ Predicted | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` | Row Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `app_or_account` | 29 | 0 | 0 | 1 | 0 | 0 | 30 |
| `food_quality` | 2 | 26 | 0 | 0 | 1 | 1 | 30 |
| `late_delivery` | 1 | 0 | 28 | 0 | 1 | 0 | 30 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| `refund_status` | 1 | 0 | 0 | 0 | 28 | 1 | 30 |
| `wrong_or_missing_item` | 0 | 0 | 1 | 0 | 1 | 28 | 30 |

## 6. Model Comparison, Error Analysis & Final Choice

### Classifier 1 vs. Classifier 2 (Test Set F1 Comparison)

| Category | Classifier 1 (TF-IDF + LR) F1 | Classifier 2 (MiniLM + MLP) F1 |
| --- | ---: | ---: |
| `app_or_account` | 0.9180 | 0.9206 |
| `food_quality` | 0.9655 | 0.9286 |
| `late_delivery` | 0.9508 | 0.9492 |
| `payment_failure` | 0.9677 | 0.9836 |
| `refund_status` | 0.9474 | 0.9180 |
| `wrong_or_missing_item` | 0.9508 | 0.9333 |
| **Macro-F1** | **0.9500** | **0.9389** |

### Error Analysis (6 Distinct Misclassified Test Tickets)

| Classifier | Test Ticket Text | True Category | Predicted Category | Likely Cause |
| --- | --- | --- | --- | --- |
| Classifier 1 (TF-IDF + LR) | `Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!` | `refund_status` | `wrong_or_missing_item` | A second distracting complaint (`also they packed the wrong item and forgot the extra side`) adds multiple high-weight item words that outweigh the refund clause. |
| Classifier 1 (TF-IDF + LR) | `refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks` | `refund_status` | `payment_failure` | A second distracting complaint (`also transaction declined error but balance reduced`) and vocabulary overlap around bank/balance/transaction push the score toward `payment_failure`. |
| Classifier 1 (TF-IDF + LR) | `MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice` | `wrong_or_missing_item` | `late_delivery` | The second distracting complaint (`ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK`) introduces strong delivery keywords (`delivery`, `partner`, `tracker`, `stuck`) that dominate. |
| Classifier 1 (TF-IDF + LR) | `FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART` | `food_quality` | `app_or_account` | The second distracting complaint (`ALSO THE APP CRASHES EVERY TIME I OPEN THE CART`) adds dense app-issue tokens (`app`, `crash`, `open`, `cart`) with stronger weight than the food-quality clause. |
| Classifier 1 (TF-IDF + LR) | `the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank` | `late_delivery` | `app_or_account` | The second distracting complaint (`also the promo code field does not load and the screen goes blank`) contributes several specific app-UI words (`promo`, `code`, `field`, `load`, `screen`, `blank`) alongside ambiguous `stuck` phrasing. |
| Classifier 1 (TF-IDF + LR) | `the masala dosa was spilled everywhere and the packing was leaking, also the item I paid for is missing in the delivery order #ORD001101` | `food_quality` | `wrong_or_missing_item` | The second distracting complaint (`also the item I paid for is missing in the delivery`) injects explicit missing-item cues (`item`, `missing`) and shares packaging/delivery context with `wrong_or_missing_item`. |

### Chosen Routing Classifier for Parts E and F
We choose **Classifier 1 (`TF-IDF + LogisticRegression`, `models/ticket_tfidf_v1.pkl`)** for `classify_ticket(text)` in Parts E and F because it achieves a higher test macro-F1 (`0.9500` vs `0.9389`), makes fewer test mistakes (`9` vs `11`), and runs instantly on CPU without needing to load `all-MiniLM-L6-v2` and PyTorch at prediction time.
