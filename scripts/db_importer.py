"""
db_importer.py — Importa todos los CSV a SQLite
"""
import sqlite3, json, os, csv
from datetime import datetime

DB_PATH    = os.path.join(os.path.dirname(__file__), '..', 'db', 'datasets.db')
SEEDS_DIR  = os.path.join(os.path.dirname(__file__), '..', 'seeds')
CATALOG_PATH = os.path.join(SEEDS_DIR, '_catalog.json')
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

db = sqlite3.connect(DB_PATH)
db.row_factory = sqlite3.Row
db.execute("PRAGMA journal_mode=WAL")
db.execute("PRAGMA foreign_keys=ON")

db.executescript("""
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY, name TEXT, dialect TEXT, source TEXT, url TEXT,
    format TEXT, license TEXT, description TEXT, kaggle_cmd TEXT,
    total_samples INTEGER DEFAULT 0, total_classes INTEGER DEFAULT 0,
    status TEXT DEFAULT 'pending', is_active INTEGER DEFAULT 0,
    imported_at DATETIME, created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS active_datasets (
    dialect TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (dataset_id) REFERENCES datasets(id)
);
CREATE TABLE IF NOT EXISTS landmark_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id TEXT NOT NULL,
    dialect TEXT NOT NULL, label TEXT NOT NULL, landmarks_json TEXT NOT NULL,
    split TEXT DEFAULT 'train', created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (dataset_id) REFERENCES datasets(id)
);
CREATE INDEX IF NOT EXISTS idx_samples_dataset ON landmark_samples(dataset_id, label);
CREATE INDEX IF NOT EXISTS idx_samples_dialect ON landmark_samples(dialect, label);
CREATE INDEX IF NOT EXISTS idx_samples_split   ON landmark_samples(dataset_id, split, label);
CREATE TABLE IF NOT EXISTS import_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id TEXT, action TEXT,
    details TEXT, created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
""")
db.commit()

with open(CATALOG_PATH, encoding='utf-8') as f:
    catalog = json.load(f)

print("📦 Importando datasets...\n")

for meta in catalog:
    db.execute("""INSERT OR REPLACE INTO datasets
        (id,name,dialect,source,url,format,license,description,kaggle_cmd,total_samples,total_classes,status)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (meta['id'],meta['name'],meta['dialect'],meta['source'],meta['url'],
         meta['format'],meta['license'],meta['description'],meta['kaggle_cmd'],
         meta['total_samples'],meta['classes'] if isinstance(meta['classes'],int) else len(str(meta.get('classes',''))),
         meta['status']))
    db.commit()
    db.execute("DELETE FROM landmark_samples WHERE dataset_id=?", (meta['id'],))

    csv_path = os.path.join(SEEDS_DIR, f"{meta['id']}.csv")
    if not os.path.exists(csv_path):
        print(f"  ⚠️  Sin CSV para {meta['id']}")
        continue

    rows_insert = []
    total = 0

    with open(csv_path, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        headers = [h.strip() for h in reader.fieldnames]
        # Las columnas de landmarks son todas las que no son label/dialect/dataset_id
        lm_cols = [h for h in headers if h not in ('label','dialect','dataset_id')]

        for i, row in enumerate(reader):
            label   = row['label'].strip()
            dialect = row['dialect'].strip()

            # Agrupar en 21 puntos × [x,y,z]
            points = []
            for k in range(0, len(lm_cols), 3):
                x = float(row[lm_cols[k]])
                y = float(row[lm_cols[k+1]])
                z = float(row[lm_cols[k+2]])
                points.append([round(x,5), round(y,5), round(z,5)])

            lm_json = json.dumps(points)
            r = i % 20
            split = 'train' if r < 14 else 'val' if r < 17 else 'test'

            rows_insert.append((meta['id'], dialect, label, lm_json, split))
            total += 1

            if len(rows_insert) >= 500:
                db.executemany(
                    "INSERT INTO landmark_samples (dataset_id,dialect,label,landmarks_json,split) VALUES (?,?,?,?,?)",
                    rows_insert)
                db.commit()
                rows_insert = []

    if rows_insert:
        db.executemany(
            "INSERT INTO landmark_samples (dataset_id,dialect,label,landmarks_json,split) VALUES (?,?,?,?,?)",
            rows_insert)
        db.commit()

    db.execute("UPDATE datasets SET total_samples=?,status='imported',imported_at=? WHERE id=?",
               (total, datetime.now().isoformat(), meta['id']))
    db.commit()
    print(f"  ✅ {meta['dialect']:<8} | {meta['id']:<28} | {total:>6,} muestras")

# Defaults activos por dialecto
defaults = {
    'ASL':'asl_google','LESCO':'lesco_synthetic','LSE':'lse_spanish',
    'LSM':'lsm_mexican','BSL':'bsl_british','ISL':'isl_landmarks',
    'DGS':'dgs_german','LESSA':'lessa_elsalvador','LSA':'lsa_argentina',
}

print("\n🔧 Activando datasets por defecto...\n")
for dialect, ds_id in defaults.items():
    if db.execute("SELECT id FROM datasets WHERE id=?",(ds_id,)).fetchone():
        db.execute("INSERT OR REPLACE INTO active_datasets (dialect,dataset_id,updated_at) VALUES (?,?,?)",
                   (dialect, ds_id, datetime.now().isoformat()))
        db.execute("UPDATE datasets SET is_active=0 WHERE dialect=?", (dialect,))
        db.execute("UPDATE datasets SET is_active=1 WHERE id=?",      (ds_id,))
        print(f"  {dialect:<8} → {ds_id}")
db.commit()

stats = db.execute("SELECT dialect,id,name,total_samples,is_active,status FROM datasets ORDER BY dialect,is_active DESC").fetchall()
print(f"\n{'Dialecto':<8} {'Estado':<12} {'Activo':<10} {'Muestras':>8}  Dataset")
print("─"*72)
for s in stats:
    a = '★' if s['is_active'] else ''
    print(f"{s['dialect']:<8} {s['status']:<12} {a:<10} {s['total_samples']:>8,}  {s['name'][:28]}")
total_all = db.execute("SELECT SUM(total_samples) FROM datasets").fetchone()[0]
print("─"*72)
print(f"TOTAL{'':<49}{total_all:>8,}")
print(f"\n✅ DB: {DB_PATH}")
db.close()
