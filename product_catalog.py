"""Local product master mapping; validation checks structure, not commercial identity."""
from pathlib import Path
from io import BytesIO
import hashlib
import os
import tempfile
import pandas as pd

FIELDS = ['item_id', 'product_name', 'brand', 'upc', 'source']

def validate_catalog(content: bytes, allowed_ids):
    frame = pd.read_csv(BytesIO(content), dtype=str, keep_default_na=False, encoding='utf-8-sig')
    missing = set(FIELDS) - set(frame.columns)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    frame = frame[FIELDS].apply(lambda col: col.str.strip())
    if frame.empty:
        raise ValueError('The catalog has no product rows.')
    for field in ['item_id', 'product_name', 'source']:
        if frame[field].eq('').any():
            raise ValueError(f'{field} must be supplied for every row.')
    if frame.item_id.duplicated().any():
        raise ValueError('Duplicate product identifiers: ' + ', '.join(frame.loc[frame.item_id.duplicated(), 'item_id'].unique()[:5]))
    unknown = sorted(set(frame.item_id) - set(allowed_ids))
    if unknown:
        raise ValueError('Unknown M5 product identifiers: ' + ', '.join(unknown[:5]))
    if (~frame.upc.str.fullmatch(r'|[0-9]{8}|[0-9]{12}|[0-9]{13}|[0-9]{14}')).any():
        raise ValueError('Barcode must be blank or contain 8, 12, 13 or 14 digits. Preserve leading zeros.')
    return frame.sort_values('item_id').reset_index(drop=True)

def load_catalog(path: Path, allowed_ids):
    if not path.exists():
        return pd.DataFrame(columns=FIELDS)
    return validate_catalog(path.read_bytes(), allowed_ids)

def save_catalog(frame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    os.close(fd)
    try:
        frame[FIELDS].to_csv(temporary, index=False, encoding='utf-8-sig')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def suggested_action(recent, forecast, change):
    """Forecast-based review flags, not inventory or purchase-order instructions."""
    if pd.notna(forecast):
        if recent == 0 and forecast > 0:
            return 'Check renewed demand', 'Review availability and product status'
        if recent > 0 and 100 * forecast >= 110 * recent:
            return 'Expected to rise', 'Review stock and incoming orders'
        if recent > 0 and 100 * forecast <= 90 * recent:
            return 'Expected to decline', 'Review planned order quantities'
        return 'Broadly stable', 'Monitor sales and inventory'
    if change > 0: return 'Sales rising', 'Review availability; forecast unavailable'
    if change < 0: return 'Sales declining', 'Review recent performance; forecast unavailable'
    return 'No sales change', 'Monitor sales; forecast unavailable'
