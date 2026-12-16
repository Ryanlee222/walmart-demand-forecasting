from pathlib import Path
import logging, os
ROOT = Path(__file__).resolve().parent
RAW = ROOT/'data'/'raw'
PROCESSED = ROOT/'data'/'processed'
DB = ROOT/'database'/'walmart.duckdb'
LOG = ROOT/'logs'
MODELS = ROOT/'models'
for folder in (RAW, PROCESSED, DB.parent, LOG, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

def sqlstr(value):
    return "'" + str(value).replace('\\','/').replace("'", "''") + "'"

def connect(path=DB, read_only=False):
    import duckdb
    con = duckdb.connect(str(path), read_only=read_only)
    con.execute(f'SET threads = {min(4, os.cpu_count() or 2)}')
    if not read_only:
        con.execute("SET memory_limit = '3GB'")
        con.execute(f'SET temp_directory = {sqlstr(DB.parent / "temp")}')
        con.execute('SET preserve_insertion_order = false')
    return con

def logger(name):
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    if not log.handlers:
        fmt = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
        for handler in (logging.StreamHandler(), logging.FileHandler(LOG/f'{name}.log', encoding='utf-8')):
            handler.setFormatter(fmt); log.addHandler(handler)
    return log
