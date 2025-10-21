from dataclasses import dataclass


@dataclass
class Transaction:
    timestamp: str
    transaction_type: str
    asset: str
    quantity_transacted: float
    price_currency: str
    price_at_transaction: float
    subtotal: float
    total: float

