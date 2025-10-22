#!/usr/bin/env python3
"""
FastAPI backend for OCR transaction extraction.
"""

import os
import tempfile
from typing import Optional, List
from dataclasses import asdict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import httpx
from pydantic import BaseModel, HttpUrl

from ocr_engine import OCREngine
from models import Transaction


# Initialize OCR engine (loads model once at startup)
engine = None
origins = [
    "http://localhost",
    "http://localhost:5173",
]

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    global engine
    # Startup: Load the model
    print("Loading OCR engine...")
    engine = OCREngine()
    print("OCR engine ready!")
    
    yield
    
    # Shutdown: Clean up if needed
    print("Shutting down...")


# Initialize FastAPI app
app = FastAPI(
    title="OCR Transaction Extractor API",
    description="Extract transaction data from wallet statement images",
    version="1.0.0",
    lifespan=lifespan
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class ParseRequest(BaseModel):
    """Request model for parsing from URL or file path."""
    url: Optional[HttpUrl] = None
    file_path: Optional[str] = None
    transaction_types: Optional[List[str]] = ["Deposit", "Withdrawal"]


class TransactionResponse(BaseModel):
    """Response model for transactions."""
    success: bool
    count: int
    transactions: List[dict]
    message: Optional[str] = None


class ExchangeRateRequest(BaseModel):
    """Request model for fetching exchange rates."""
    dates: List[str]  # Array of dates in YYYY-MM-DD format
    currency: str  # Currency code (e.g., "USD", "EUR")


class RateData(BaseModel):
    """Bid and ask rates for a date."""
    bid: float
    ask: float


class ExchangeRateResponse(BaseModel):
    """Response model for exchange rates."""
    success: bool
    currency: str
    rates: dict  # Map of date -> {bid, ask}
    message: Optional[str] = None


async def download_file_from_url(url: str) -> str:
    """Download file from URL to temporary location."""
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
        response.raise_for_status()
        
        # Create temporary file
        suffix = os.path.splitext(url)[-1] or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(response.content)
            return tmp_file.name


async def fetch_rates_range(
    client: httpx.AsyncClient,
    currency: str,
    start_date: str,
    end_date: str
) -> dict:
    """
    Fetch all exchange rates for a date range from NBP API.
    Uses Table C (bid/ask rates) - returns both bid and ask rates.
    
    Args:
        client: httpx AsyncClient
        currency: Currency code (e.g., "EUR")
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        
    Returns:
        Dictionary mapping date -> {"bid": float, "ask": float}
    """
    try:
        # NBP API supports date ranges: /rates/c/{currency}/{startDate}/{endDate}/
        url = f"http://api.nbp.pl/api/exchangerates/rates/c/{currency.lower()}/{start_date}/{end_date}/?format=json"
        response = await client.get(url, timeout=15.0)
        
        if response.status_code == 200:
            data = response.json()
            # Build a map of date -> {bid, ask}
            rates_map = {}
            for rate_entry in data["rates"]:
                date = rate_entry["effectiveDate"]
                rates_map[date] = {
                    "bid": rate_entry["bid"],
                    "ask": rate_entry["ask"]
                }
            return rates_map
        else:
            return {}
            
    except Exception:
        return {}


def find_nearest_previous_rate(requested_date: str, rates_map: dict) -> Optional[dict]:
    """
    Find the nearest previous rate for a requested date.
    
    Args:
        requested_date: Date in YYYY-MM-DD format
        rates_map: Dictionary of date -> {"bid": float, "ask": float}
        
    Returns:
        {"bid": float, "ask": float} for the nearest previous date, or None if not found
    """
    requested_dt = datetime.strptime(requested_date, "%Y-%m-%d")
    
    # Sort available dates (most recent first)
    available_dates = sorted(rates_map.keys(), reverse=True)
    
    # Find the nearest date that is <= requested_date
    for available_date in available_dates:
        available_dt = datetime.strptime(available_date, "%Y-%m-%d")
        if available_dt <= requested_dt:
            return rates_map[available_date]
    
    return None


@app.post("/parse-wallet-statement", response_model=TransactionResponse)
async def parse_wallet_statement(
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    file_path: Optional[str] = Form(None),
    transaction_types: Optional[str] = Form("Deposit,Withdrawal")
):
    """
    Parse wallet statement and extract transactions.
    
    Accepts one of:
    - file: Uploaded file (multipart/form-data)
    - url: URL to download image from
    - file_path: Local file path (for internal use)
    
    Args:
        file: Uploaded image file
        url: URL to image file
        file_path: Local path to image file
        transaction_types: Comma-separated list of transaction types to extract
        
    Returns:
        JSON with extracted transactions
    """
    temp_file = None
    image_path = None
    
    try:
        # Parse transaction types
        types_list = [t.strip() for t in transaction_types.split(",")]
        
        # Determine input source and get image path
        if file:
            # Save uploaded file to temp location
            suffix = os.path.splitext(file.filename)[-1] or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                content = await file.read()
                tmp_file.write(content)
                temp_file = tmp_file.name
                image_path = temp_file
                
        elif url:
            # Download from URL
            temp_file = await download_file_from_url(url)
            image_path = temp_file
            
        elif file_path:
            # Use provided file path
            if not os.path.exists(file_path):
                raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
            image_path = file_path
            
        else:
            raise HTTPException(
                status_code=400,
                detail="Must provide one of: file (upload), url, or file_path"
            )
        
        # Run OCR
        transactions = engine.extract_transactions(
            image_path,
            transaction_types=types_list
        )
        
        # Convert to dict
        transactions_dict = [asdict(t) for t in transactions]
        
        return TransactionResponse(
            success=True,
            count=len(transactions),
            transactions=transactions_dict,
            message=f"Successfully extracted {len(transactions)} transactions"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")
        
    finally:
        # Clean up temp file if created
        if temp_file and os.path.exists(temp_file):
            try:
                os.unlink(temp_file)
            except:
                pass


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": engine is not None
    }


@app.post("/get-exchange-rates", response_model=ExchangeRateResponse)
async def get_exchange_rates(request: ExchangeRateRequest):
    """
    Fetch exchange rates from NBP (Polish National Bank) API for given dates and currency.
    Uses Table C (bid/ask rates) - returns both bid and ask rates.
    
    Makes a SINGLE API call for the date range (earliest - buffer) to (latest),
    then matches each requested date to the nearest previous available rate.
    
    Args:
        request: ExchangeRateRequest with dates array and currency code
        
    Returns:
        JSON with map of original_date -> {"bid": float, "ask": float}
        (using rates from nearest previous available date)
    """
    try:
        if not request.dates:
            raise HTTPException(status_code=400, detail="No dates provided")
        
        # Parse all dates
        parsed_dates = []
        for date_str in request.dates:
            try:
                parsed_dates.append(datetime.strptime(date_str, "%Y-%m-%d"))
            except ValueError:
                raise HTTPException(status_code=400, detail=f"Invalid date format: {date_str}")
        
        # Find earliest and latest dates
        earliest_date = min(parsed_dates)
        latest_date = max(parsed_dates)
        
        # Add buffer to earliest date (account for weekends/holidays)
        # 10 days should cover long weekends and holidays
        buffer_days = 10
        start_date = earliest_date - timedelta(days=buffer_days)
        
        # Format dates for API
        start_date_str = start_date.strftime("%Y-%m-%d")
        end_date_str = latest_date.strftime("%Y-%m-%d")
        
        # Make ONE API call for the entire range
        async with httpx.AsyncClient() as client:
            rates_map = await fetch_rates_range(
                client=client,
                currency=request.currency,
                start_date=start_date_str,
                end_date=end_date_str
            )
        
        if not rates_map:
            raise HTTPException(
                status_code=400,
                detail=f"No rates found for {request.currency} in the date range"
            )
        
        # Match each requested date to nearest previous rate
        result_rates = {}
        errors = []
        
        for original_date_str in request.dates:
            rate = find_nearest_previous_rate(original_date_str, rates_map)
            if rate is not None:
                result_rates[original_date_str] = rate
            else:
                errors.append(f"{original_date_str}: No rate found")
        
        if not result_rates and errors:
            raise HTTPException(
                status_code=400,
                detail=f"No rates found. Errors: {'; '.join(errors)}"
            )
        
        message = f"Successfully fetched {len(result_rates)} rates (1 API call)"
        if errors:
            message += f". {len(errors)} dates failed: {'; '.join(errors[:3])}"
            if len(errors) > 3:
                message += f" (and {len(errors) - 3} more)"
        
        return ExchangeRateResponse(
            success=True,
            currency=request.currency.upper(),
            rates=result_rates,
            message=message
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching rates: {str(e)}")


@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "message": "OCR Transaction Extractor API",
        "docs": "/docs",
        "health": "/health"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

