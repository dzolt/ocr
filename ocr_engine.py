import json
from typing import List, Tuple, Optional
from dataclasses import asdict
from PIL import Image
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

from config import (
    MODEL_CHECKPOINT,
    MIN_PIXELS,
    MAX_PIXELS,
    DEVICE,
    ATTN_IMPLEMENTATION,
    DEFAULT_MAX_NEW_TOKENS
)
from models import Transaction
from utils import parse_json, parse_number


class OCREngine:
    """OCR Engine for extracting table data from images using Qwen3-VL model."""
    
    def __init__(self):
        """Initialize the OCR engine by loading the model and processor."""
        print(f"Loading model: {MODEL_CHECKPOINT}...")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_CHECKPOINT,
            torch_dtype=torch.bfloat16,
            attn_implementation=ATTN_IMPLEMENTATION,
            device_map="auto"
        )
        
        self.processor = AutoProcessor.from_pretrained(
            MODEL_CHECKPOINT,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS
        )
        print("Model loaded successfully!")
    
    def inference(
        self,
        image_path: str,
        prompt: str,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        return_input: bool = False
    ) -> Tuple[str, Optional[dict]]:
        """
        Run inference on an image with the given prompt.
        
        Args:
            image_path: Path to the image file
            prompt: Text prompt for the model
            max_new_tokens: Maximum number of tokens to generate
            return_input: Whether to return the processed inputs
            
        Returns:
            Tuple of (response_text, inputs) if return_input=True, else just response_text
        """
        image = Image.open(image_path)
        image_local_path = "file://" + image_path
        
        messages = [
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"image": image_local_path},
            ]}
        ]
        
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt"
        )
        inputs = inputs.to(DEVICE)
        
        output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, output_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )
        
        if return_input:
            return output_text[0], inputs
        else:
            return output_text[0]
    
    def extract_transactions(
        self,
        image_path: str,
        transaction_types: Optional[List[str]] = None
    ) -> List[Transaction]:
        """
        Extract transactions from a table image.
        
        Args:
            image_path: Path to the image containing the table
            transaction_types: List of transaction types to filter (e.g., ["Deposit", "Withdrawal"])
            
        Returns:
            List of Transaction objects
        """
        if transaction_types is None:
            transaction_types = ["Deposit", "Withdrawal"]
        
        types_str = " and ".join([f"'{t}'" for t in transaction_types])
        prompt = (
            f"Spotting all the text in the image with line-level, and output in JSON format as "
            f"[{{'timestamp': 'timestamp', 'transaction_type': 'transaction_type', 'asset': 'asset', "
            f"'quantity_transacted': 'quantity_transacted', 'price_currency': 'price_currency', "
            f"'price_at_transaction': 'price_at_transaction', 'subtotal': 'subtotal', 'total': 'total'}}, ...]. "
            f"Skip Notes Column entirely. Return only rows with Transaction Type of {types_str}."
        )
        
        response = self.inference(image_path, prompt)
        
        # Parse JSON from markdown code block
        json_text = parse_json(response)
        data = json.loads(json_text)
        
        # Map JSON to Transaction objects
        transactions: List[Transaction] = []
        for item in data:
            transaction = Transaction(
                timestamp=item.get("timestamp", ""),
                transaction_type=item.get("transaction_type", ""),
                asset=item.get("asset", ""),
                quantity_transacted=parse_number(item.get("quantity_transacted", "")),
                price_currency=item.get("price_currency", ""),
                price_at_transaction=parse_number(item.get("price_at_transaction", "")),
                subtotal=parse_number(item.get("subtotal", "")),
                total=parse_number(item.get("total", ""))
            )
            transactions.append(transaction)
        
        return transactions
    
    def transactions_to_json(self, transactions: List[Transaction]) -> str:
        """Convert list of transactions to JSON string."""
        return json.dumps(
            [asdict(t) for t in transactions],
            indent=2,
            ensure_ascii=False
        )

