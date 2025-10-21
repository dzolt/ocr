#!/usr/bin/env python3
"""
OCR Engine for extracting transaction data from table images.
"""

from ocr_engine import OCREngine


def main():
    # Initialize the OCR engine
    engine = OCREngine()
    
    # Path to your image
    image_path = "./crypto.jpg"
    
    # Extract transactions (Deposits and Withdrawals only)
    print("\nExtracting transactions...")
    transactions = engine.extract_transactions(
        image_path,
        transaction_types=["Deposit", "Withdrawal"]
    )
    
    # Print results
    print(f"\n=== Parsed {len(transactions)} Transactions ===\n")
    for t in transactions:
        print(f"{t.timestamp} | {t.transaction_type} | {t.asset} | "
              f"{t.quantity_transacted} | {t.total}")
    
    # Convert to JSON for frontend
    transactions_json = engine.transactions_to_json(transactions)
    print("\n=== JSON for Frontend ===")
    print(transactions_json)
    
    # Return transactions for programmatic use
    return transactions


if __name__ == "__main__":
    main()

