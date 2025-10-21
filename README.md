# OCR Engine - Table Transaction Extractor

Extract transaction data from table images using Qwen3-VL vision-language model.

## Project Structure

```
.
├── config.py          # Configuration constants (model, device, tokens)
├── models.py          # Data models (Transaction dataclass)
├── utils.py           # Helper functions (parsing, image processing)
├── ocr_engine.py      # Main OCR engine logic
├── api.py             # FastAPI backend server
├── main.py            # CLI entry point
├── requirements.txt   # Python dependencies
└── crypto.jpg         # Example image
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. **Option A: Run as API Server**
```bash
python api.py
```
Server starts at `http://localhost:8000`
- API docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

3. **Option B: Run as CLI**
```bash
python main.py
```

## Usage

### API Endpoints

#### 1. Parse Wallet Statement (`/parse-wallet-statement`)

Extract transactions from wallet statement images.

##### Upload File (curl)
```bash
curl -X POST "http://localhost:8000/parse-wallet-statement" \
  -F "file=@crypto.jpg" \
  -F "transaction_types=Deposit,Withdrawal"
```

##### From URL
```bash
curl -X POST "http://localhost:8000/parse-wallet-statement" \
  -F "url=https://example.com/statement.jpg" \
  -F "transaction_types=Deposit,Withdrawal"
```

##### From File Path (internal use)
```bash
curl -X POST "http://localhost:8000/parse-wallet-statement" \
  -F "file_path=/path/to/crypto.jpg" \
  -F "transaction_types=Deposit,Withdrawal"
```

##### JavaScript/Frontend Example
```javascript
// Upload file
const formData = new FormData();
formData.append('file', fileInput.files[0]);
formData.append('transaction_types', 'Deposit,Withdrawal');

const response = await fetch('http://localhost:8000/parse-wallet-statement', {
  method: 'POST',
  body: formData
});

const data = await response.json();
console.log(data.transactions);
```

#### 2. Get Exchange Rates (`/get-exchange-rates`)

Fetch historical exchange rates from NBP (Polish National Bank) API.
**Uses Table C** (bid/ask rates) - returns the **ask rate** (buying/purchase rate for foreign currency).

##### Using curl
```bash
curl -X POST "http://localhost:8000/get-exchange-rates" \
  -H "Content-Type: application/json" \
  -d '{
    "dates": ["2024-08-04", "2024-07-23", "2024-05-17"],
    "currency": "EUR"
  }'
```

##### JavaScript/Frontend Example
```javascript
const response = await fetch('http://localhost:8000/get-exchange-rates', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    dates: ['2024-08-04', '2024-07-23', '2024-05-17'],
    currency: 'EUR'
  })
});

const data = await response.json();
// Access rates with bid/ask
console.log(data.rates['2024-08-04'].ask);  // 4.3085 (buying rate)
console.log(data.rates['2024-08-04'].bid);  // 4.2231 (selling rate)
```

##### Response Format
```json
{
  "success": true,
  "currency": "EUR",
  "rates": {
    "2024-08-04": {
      "bid": 4.2231,
      "ask": 4.3085
    },
    "2024-07-23": {
      "bid": 4.2012,
      "ask": 4.2866
    },
    "2024-05-17": {
      "bid": 4.2231,
      "ask": 4.3085
    }
  },
  "message": "Successfully fetched 3 rates (1 API call)"
}
```

**Supported Currencies:** USD, EUR, GBP, CHF, and more (see [NBP API](http://api.nbp.pl/))

**About Table C (Bid/Ask Rates):**
- **Table A** (mid rates): Average reference rates
- **Table C** (bid/ask): Actual trading rates used by banks - **both returned by API**
  - **Ask rate**: Rate for buying foreign currency (spending PLN) - use for purchases
  - **Bid rate**: Rate for selling foreign currency (receiving PLN) - use for sales

The API returns **both bid and ask rates**, allowing you to choose the appropriate rate:
- Use **ask** for wallet purchases/deposits (cost to buy foreign currency)
- Use **bid** for wallet sales/withdrawals (amount received when selling)

**Optimized: Single API Call**
Instead of making multiple calls per date, the API makes **ONE call** for the entire date range:
1. Finds earliest and latest dates from your request
2. Fetches all rates from `(earliest - 10 days)` to `latest` in **one call**
3. Matches each requested date to the nearest previous available rate

**Smart Fallback:** If a date falls on a weekend/holiday (no data available), it automatically uses the nearest previous working day's rate. The response keeps your original date.

**Example:**
- You request: `["2024-08-03", "2024-07-23", "2024-05-17"]` (Saturday included)
- API makes: **1 call** for range `2024-05-07` to `2024-08-03`
- Gets all rates in range (skipping weekends automatically)
- Response: Maps each date to nearest previous rate with bid/ask
  - `"2024-08-03": {"bid": 4.2231, "ask": 4.3085}` (using 2024-08-02 Friday's rates)
  - `"2024-07-23": {"bid": 4.2012, "ask": 4.2866}` (exact match)
  - etc.

---

### Python CLI Usage

```python
from ocr_engine import OCREngine

# Initialize engine (loads model)
engine = OCREngine()

# Extract transactions
transactions = engine.extract_transactions(
    "./crypto.jpg",
    transaction_types=["Deposit", "Withdrawal"]
)

# Convert to JSON
json_output = engine.transactions_to_json(transactions)
```

### Custom Inference

```python
# Run custom prompt
response = engine.inference(
    image_path="./image.jpg",
    prompt="Your custom prompt here",
    max_new_tokens=2048
)
```

## Configuration

Edit `config.py` to customize:
- `MODEL_CHECKPOINT` - Model to use
- `MIN_PIXELS` / `MAX_PIXELS` - Visual token limits (affects speed/accuracy)
- `DEVICE` - "mps" for macOS, "cuda" for NVIDIA GPU
- `ATTN_IMPLEMENTATION` - "sdpa" for macOS, "flash_attention_2" for CUDA

## Features

- ✅ Automatic table extraction from images using Qwen3-VL
- ✅ JSON output with typed fields (numbers as floats, not strings)
- ✅ Currency symbol handling (€, $, £, ¥)
- ✅ Exchange rate fetching from NBP API
- ✅ FastAPI backend with automatic API docs
- ✅ Modular, maintainable code structure
- ✅ Optimized for Apple Silicon (MPS) and NVIDIA GPUs
- ✅ Configurable visual token limits for speed/accuracy tradeoff

## API Response Format

```json
{
  "success": true,
  "count": 8,
  "message": "Successfully extracted 8 transactions",
  "transactions": [
    {
      "timestamp": "2024-08-04 18:48:10 UTC",
      "transaction_type": "Deposit",
      "asset": "EUR",
      "quantity_transacted": 100.0,
      "price_currency": "EUR",
      "price_at_transaction": 1.0,
      "subtotal": 100.0,
      "total": 100.0
    },
    {
      "timestamp": "2024-05-17 12:00:43 UTC",
      "transaction_type": "Withdrawal",
      "asset": "EUR",
      "quantity_transacted": -918.04,
      "price_currency": "EUR",
      "price_at_transaction": 1.0,
      "subtotal": 918.04,
      "total": 918.04
    }
  ]
}
```

