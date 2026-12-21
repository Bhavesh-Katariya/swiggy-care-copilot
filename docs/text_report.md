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
