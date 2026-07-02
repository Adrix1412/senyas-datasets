"""
kaggle_downloader.py
Descarga datasets reales de Kaggle e importa a la DB.
Uso: python kaggle_downloader.py --dataset asl_google
     python kaggle_downloader.py --all
     python kaggle_downloader.py --list
"""
import argparse, os, subprocess, sys, json, sqlite3, zipfile, shutil
from datetime import datetime

SEEDS_DIR = os.path.join(os.path.dirname(__file__), '..', 'seeds')
DB_PATH   = os.path.join(os.path.dirname(__file__), '..', 'db', 'datasets.db')
DL_DIR    = os.path.join(os.path.dirname(__file__), '..', 'downloads')
os.makedirs(DL_DIR, exist_ok=True)

KAGGLE_DATASETS = {
    'asl_alphabet':    'kaggle datasets download -d datamunge/sign-language-mnist',
    'asl_landmarks':   'kaggle datasets download -d srisahithis/american-sign-language-a-z-dataset-hand-landmarks',
    'asl_google':      'kaggle competitions download -c asl-signs',
    'lse_spanish':     'kaggle datasets download -d rub3ntercero/lenguaje-de-signos-espaol',
    'lessa_elsalvador':'kaggle datasets download -d kevarce/lenguaje-de-seas-de-el-salvador-lessa',
    'isl_landmarks':   'kaggle datasets download -d eraakash/indian-sign-language-hand-landmarks-dataset',
    'dgs_german':      'kaggle datasets download -d schauerstoff/complete-manual-alphabet-for-german-sign-language',
    'bsl_british':     'kaggle datasets download -d birdy654/sign-language-recognition-leap-motion',
    'isl_words':       'kaggle datasets download -d kaushikyh/indian-sign-language-words-with-landmarks',
}

NO_KAGGLE = {
    'lesco_synthetic': 'https://lesco.cenarec.go.cr (no hay dataset público — usar seed sintético)',
    'lsm_mexican':     'https://www.sciencedirect.com/science/article/pii/S2352340926004397 (descarga manual)',
    'lsa_argentina':   'https://arxiv.org/abs/2211.15481 (descarga manual desde paper)',
}

def check_kaggle():
    try:
        result = subprocess.run(['kaggle', '--version'], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False

def download_dataset(ds_id):
    if ds_id in NO_KAGGLE:
        print(f"\n⚠️  {ds_id} no está en Kaggle:")
        print(f"   {NO_KAGGLE[ds_id]}")
        print("   El seed sintético sigue activo en la DB.")
        return False

    if ds_id not in KAGGLE_DATASETS:
        print(f"❌ Dataset desconocido: {ds_id}")
        return False

    if not check_kaggle():
        print("❌ Kaggle CLI no encontrado. Instalar: pip install kaggle")
        print("   Luego configurar ~/.kaggle/kaggle.json con tu API key")
        return False

    cmd = KAGGLE_DATASETS[ds_id] + f' -p {DL_DIR}/{ds_id}'
    print(f"⬇️  Descargando {ds_id}...")
    print(f"   Comando: {cmd}\n")

    result = subprocess.run(cmd.split(), capture_output=False)

    if result.returncode != 0:
        print(f"❌ Error descargando {ds_id}")
        return False

    print(f"✅ Descargado en {DL_DIR}/{ds_id}")

    # Extraer ZIP si es necesario
    zip_path = os.path.join(DL_DIR, ds_id)
    for f in os.listdir(zip_path) if os.path.exists(zip_path) else []:
        if f.endswith('.zip'):
            with zipfile.ZipFile(os.path.join(zip_path, f), 'r') as z:
                z.extractall(zip_path)
            print(f"   Extraído: {f}")

    # Actualizar status en DB
    if os.path.exists(DB_PATH):
        db = sqlite3.connect(DB_PATH)
        db.execute("UPDATE datasets SET status='downloaded' WHERE id=?", (ds_id,))
        db.commit()
        db.close()

    print(f"\n📥 Dataset descargado. Ahora importar con:")
    print(f"   python scripts/process_real_dataset.py --dataset {ds_id} --path {zip_path}")
    return True

def list_datasets():
    print("\n📋 Datasets disponibles:\n")
    print(f"{'ID':<25} {'Estado Kaggle':<15} {'Comando'}")
    print("─" * 80)
    for ds_id, cmd in KAGGLE_DATASETS.items():
        print(f"{ds_id:<25} {'✅ Kaggle':<15} {cmd[:55]}")
    for ds_id, url in NO_KAGGLE.items():
        print(f"{ds_id:<25} {'⚠️  Manual':<15} {url[:55]}")
    print()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Descargador de datasets de Kaggle para Señas')
    parser.add_argument('--dataset', help='ID del dataset a descargar')
    parser.add_argument('--all',     action='store_true', help='Descargar todos (puede tomar mucho tiempo)')
    parser.add_argument('--list',    action='store_true', help='Listar datasets disponibles')
    args = parser.parse_args()

    if args.list:
        list_datasets()
    elif args.all:
        print("⬇️  Descargando todos los datasets de Kaggle...\n")
        for ds_id in KAGGLE_DATASETS:
            download_dataset(ds_id)
    elif args.dataset:
        download_dataset(args.dataset)
    else:
        parser.print_help()
        print("\n💡 Ejemplos:")
        print("   python scripts/kaggle_downloader.py --list")
        print("   python scripts/kaggle_downloader.py --dataset asl_google")
        print("   python scripts/kaggle_downloader.py --all")
