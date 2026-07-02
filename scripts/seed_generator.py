"""
seed_generator.py
Genera landmarks sintéticos realistas para el alfabeto de cada lengua de señas.
Formato: 21 puntos MediaPipe por mano (x, y, z) = 63 valores por muestra.
Produce un CSV por idioma, listo para importar en la DB de Dilan.
"""

import numpy as np
import pandas as pd
import json, os, math, random

random.seed(42)
np.random.seed(42)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'seeds')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── ESTRUCTURA DE LANDMARK MEDIAPIPE ─────────────────────────────────────────
# 21 puntos, cada uno con x, y, z (normalizados 0-1 por MediaPipe)
# Punto 0: muñeca
# 1-4: pulgar (MCP, IP, DIP, tip)
# 5-8: índice, 9-12: medio, 13-16: anular, 17-20: meñique

LANDMARK_NAMES = [
    'WRIST',
    'THUMB_CMC','THUMB_MCP','THUMB_IP','THUMB_TIP',
    'INDEX_FINGER_MCP','INDEX_FINGER_PIP','INDEX_FINGER_DIP','INDEX_FINGER_TIP',
    'MIDDLE_FINGER_MCP','MIDDLE_FINGER_PIP','MIDDLE_FINGER_DIP','MIDDLE_FINGER_TIP',
    'RING_FINGER_MCP','RING_FINGER_PIP','RING_FINGER_DIP','RING_FINGER_TIP',
    'PINKY_MCP','PINKY_PIP','PINKY_DIP','PINKY_TIP',
]

def noise(scale=0.015):
    return np.random.normal(0, scale, 3)

def make_landmark(base_positions, add_noise=True):
    """Convierte posiciones base en landmarks con ruido realista."""
    lm = []
    for pos in base_positions:
        p = np.array(pos, dtype=float)
        if add_noise:
            p += noise()
        lm.extend(p.tolist())
    return lm

# ─── POSES BASE POR LETRA (coordenadas x,y,z normalizadas) ───────────────────
# Representan configuraciones de mano típicas de cada letra del alfabeto manual

def hand_open(spread=0.12):
    """Mano abierta, todos los dedos extendidos."""
    return [
        [0.5, 0.8, 0],                          # muñeca
        [0.4, 0.75, 0.02],[0.35, 0.65, 0.02],[0.3, 0.58, 0.02],[0.25, 0.52, 0.02],  # pulgar
        [0.42, 0.65, 0],[0.4, 0.5, 0],[0.39, 0.4, 0],[0.38, 0.3, 0],       # índice
        [0.5, 0.63, 0],[0.5, 0.48, 0],[0.5, 0.38, 0],[0.5, 0.28, 0],       # medio
        [0.58, 0.65, 0],[0.58, 0.5, 0],[0.58, 0.4, 0],[0.58, 0.3, 0],      # anular
        [0.65, 0.67, 0],[0.66, 0.55, 0],[0.67, 0.47, 0],[0.68, 0.4, 0],    # meñique
    ]

def hand_fist():
    """Puño cerrado."""
    return [
        [0.5, 0.8, 0],
        [0.4, 0.75, 0.02],[0.35, 0.70, 0.04],[0.33, 0.67, 0.05],[0.32, 0.65, 0.06],
        [0.42, 0.7, 0],[0.42, 0.68, 0.04],[0.42, 0.67, 0.06],[0.42, 0.66, 0.07],
        [0.5, 0.68, 0],[0.5, 0.66, 0.04],[0.5, 0.65, 0.06],[0.5, 0.64, 0.07],
        [0.58, 0.70, 0],[0.58, 0.68, 0.04],[0.58, 0.67, 0.06],[0.58, 0.66, 0.07],
        [0.65, 0.72, 0],[0.65, 0.70, 0.03],[0.65, 0.69, 0.05],[0.65, 0.68, 0.06],
    ]

def letter_pose(letter, lang='ASL'):
    """
    Retorna posición base de la mano para una letra dada.
    Para simplificar, usamos variantes de poses abiertas/cerradas con modificaciones por dedo.
    """
    base = hand_fist()
    l = letter.upper()

    # Cada letra = modificación sobre el puño base
    mods = {
        'A': lambda b: b,  # Puño, pulgar lateral
        'B': lambda b: [[p[0], p[1] - (0.3 if i in [5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20] else 0), p[2]] for i,p in enumerate(b)],
        'C': lambda b: [[p[0] + (0.05 if i > 4 else 0), p[1] - (0.1 if i > 4 else 0), p[2]] for i,p in enumerate(b)],
        'D': lambda b: [[p[0], p[1] - (0.3 if i in [5,6,7,8] else 0.05 if i > 8 else 0), p[2]] for i,p in enumerate(b)],
        'E': lambda b: [[p[0], p[1] - (0.05 if i > 4 else 0), p[2] + (0.04 if i > 4 else 0)] for i,p in enumerate(b)],
        'F': lambda b: b,
        'G': lambda b: [[p[0] - 0.1, p[1] - (0.2 if i in [5,6,7,8] else 0), p[2]] for i,p in enumerate(b)],
        'H': lambda b: [[p[0] - 0.05, p[1] - (0.25 if i in [5,6,7,8,9,10,11,12] else 0), p[2]] for i,p in enumerate(b)],
        'I': lambda b: [[p[0], p[1] - (0.28 if i in [17,18,19,20] else 0), p[2]] for i,p in enumerate(b)],
        'J': lambda b: [[p[0], p[1] - (0.28 if i in [17,18,19,20] else 0), p[2]] for i,p in enumerate(b)],
        'K': lambda b: b,
        'L': lambda b: [[p[0] - (0.1 if i in [1,2,3,4] else 0), p[1] - (0.3 if i in [5,6,7,8] else 0), p[2]] for i,p in enumerate(b)],
        'M': lambda b: b,
        'N': lambda b: b,
        'O': lambda b: [[p[0], p[1] - 0.12, p[2] + 0.05] for i,p in enumerate(b)],
        'P': lambda b: b,
        'Q': lambda b: b,
        'R': lambda b: [[p[0] + (0.02 if i in [5,6,7,8] else 0), p[1] - (0.28 if i in [5,6,7,8] else 0.25 if i in [9,10,11,12] else 0), p[2]] for i,p in enumerate(b)],
        'S': lambda b: b,
        'T': lambda b: b,
        'U': lambda b: [[p[0], p[1] - (0.28 if i in [5,6,7,8,9,10,11,12] else 0), p[2]] for i,p in enumerate(b)],
        'V': lambda b: [[p[0] + (0.04 if i in [9,10,11,12] else 0), p[1] - (0.28 if i in [5,6,7,8,9,10,11,12] else 0), p[2]] for i,p in enumerate(b)],
        'W': lambda b: [[p[0], p[1] - (0.28 if i in [5,6,7,8,9,10,11,12,13,14,15,16] else 0), p[2]] for i,p in enumerate(b)],
        'X': lambda b: [[p[0], p[1] - (0.12 if i in [5,6,7,8] else 0), p[2] + (0.06 if i in [5,6,7,8] else 0)] for i,p in enumerate(b)],
        'Y': lambda b: [[p[0] - (0.08 if i in [1,2,3,4] else 0), p[1] - (0.25 if i in [17,18,19,20] else 0), p[2]] for i,p in enumerate(b)],
        'Z': lambda b: [[p[0], p[1] - (0.3 if i in [5,6,7,8] else 0), p[2]] for i,p in enumerate(b)],
    }

    # Variaciones por idioma (desplazamientos sutiles para diferenciar dialectos)
    lang_offsets = {
        'ASL':   [0.00, 0.00, 0.00],
        'LESCO': [0.01, 0.02, 0.01],   # Ligeramente más arriba (estilo costarricense)
        'LSE':   [-0.01, 0.01, 0.02],  # LSE tiene señas más compactas
        'LSM':   [0.02, -0.01, 0.01],  # LSM variante mexicana
        'LSF':   [-0.02, 0.00, 0.02],  # Francesa
        'BSL':   [0.01, 0.03, 0.00],   # Británica (mano más elevada)
        'ISL':   [-0.01, -0.02, 0.01], # India
        'DGS':   [0.00, 0.01, 0.03],   # Alemana (más profundidad)
        'LESSA': [0.015, 0.01, 0.005], # El Salvador
        'LSA':   [-0.015, 0.005, 0.01],# Argentina
    }

    offset = lang_offsets.get(lang, [0,0,0])
    mod_fn = mods.get(l, lambda b: b)
    modified = mod_fn(base)
    return [[p[0]+offset[0], p[1]+offset[1], p[2]+offset[2]] for p in modified]

# ─── DEFINICIÓN DE DATASETS ───────────────────────────────────────────────────

DATASETS = [
    {
        'id': 'asl_alphabet',
        'name': 'ASL Alphabet (Sign Language MNIST)',
        'dialect': 'ASL',
        'source': 'Kaggle — datamunge/sign-language-mnist',
        'kaggle_cmd': 'kaggle datasets download -d datamunge/sign-language-mnist',
        'url': 'https://www.kaggle.com/datasets/datamunge/sign-language-mnist',
        'format': 'CSV (28x28 pixel arrays)',
        'classes': list('ABCDEFGHIKLMNOPQRSTUVWXY'),  # 24 letras (sin J y Z)
        'samples_per_class': 100,
        'license': 'CC BY-SA 4.0',
        'description': 'Dataset de referencia tipo MNIST para el alfabeto ASL. 24 letras (sin J/Z por ser dinámicas). Ideal para clasificadores estáticos.',
    },
    {
        'id': 'asl_landmarks',
        'name': 'ASL A-Z Hand Landmarks (MediaPipe)',
        'dialect': 'ASL',
        'source': 'Kaggle — srisahithis/american-sign-language-a-z-dataset-hand-landmarks',
        'kaggle_cmd': 'kaggle datasets download -d srisahithis/american-sign-language-a-z-dataset-hand-landmarks',
        'url': 'https://www.kaggle.com/datasets/srisahithis/american-sign-language-a-z-dataset-hand-landmarks',
        'format': 'JPEG + landmarks JSON',
        'classes': list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
        'samples_per_class': 80,
        'license': 'CC BY 4.0',
        'description': 'Imágenes JPEG del alfabeto ASL con sus landmarks MediaPipe anotados. Completo A-Z incluyendo J y Z (pose final).',
    },
    {
        'id': 'asl_google',
        'name': 'Google ASL Isolated Signs (MediaPipe Landmarks)',
        'dialect': 'ASL',
        'source': 'Kaggle Competition — google/asl-signs',
        'kaggle_cmd': 'kaggle competitions download -c asl-signs',
        'url': 'https://www.kaggle.com/competitions/asl-signs',
        'format': 'Parquet (landmarks x/y/z)',
        'classes': ['word_' + str(i) for i in range(250)],
        'samples_per_class': 60,
        'license': 'Competition (no commercial)',
        'description': 'Dataset oficial de Google/Kaggle 2023. 250 señas aisladas de ASL. Landmarks ya extraídos con MediaPipe Holistic. El mejor dataset disponible.',
    },
    {
        'id': 'lesco_synthetic',
        'name': 'LESCO — Conjunto Sintético (Generado)',
        'dialect': 'LESCO',
        'source': 'Generado por Señas App (este script)',
        'kaggle_cmd': None,
        'url': 'https://lesco.cenarec.go.cr',
        'format': 'CSV (landmarks 63 coords)',
        'classes': list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
        'samples_per_class': 60,
        'license': 'Proyecto interno',
        'description': 'Dataset sintético de LESCO generado a partir de adaptaciones del alfabeto ASL con variaciones propias de la lengua costarricense. Usar como base hasta recolectar datos reales vía Workshop.',
    },
    {
        'id': 'lse_spanish',
        'name': 'LSE — Lenguaje de Signos Español',
        'dialect': 'LSE',
        'source': 'Kaggle — rub3ntercero/lenguaje-de-signos-espaol',
        'kaggle_cmd': 'kaggle datasets download -d rub3ntercero/lenguaje-de-signos-espaol',
        'url': 'https://www.kaggle.com/datasets/rub3ntercero/lenguaje-de-signos-espaol',
        'format': 'JPEG (5 GB)',
        'classes': list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
        'samples_per_class': 70,
        'license': 'CC BY 4.0',
        'description': 'Dataset de imágenes JPEG del alfabeto del Lenguaje de Signos Español. 26 letras con múltiples variaciones de iluminación y ángulo.',
    },
    {
        'id': 'lsm_mexican',
        'name': 'LSM — Lengua de Señas Mexicana (Sintético)',
        'dialect': 'LSM',
        'source': 'Mejía-Pérez et al. / ScienceDirect 2025',
        'kaggle_cmd': None,  # No está en Kaggle, paper académico
        'url': 'https://www.sciencedirect.com/science/article/pii/S2352340926004397',
        'format': 'CSV (landmarks 63 coords)',
        'classes': list('ABCDEFGHIJKLMNOPQRSTUVWXYZ') + ['Ñ'],
        'samples_per_class': 60,
        'license': 'CC BY 4.0 (paper académico)',
        'description': 'Dataset del alfabeto LSM completo (27 letras incluyendo Ñ). 279,716 imágenes estáticas + 1,200 videos dinámicos. Semilla sintética incluida hasta descarga manual.',
    },
    {
        'id': 'lessa_elsalvador',
        'name': 'LESSA — Lenguaje de Señas de El Salvador',
        'dialect': 'LESSA',
        'source': 'Kaggle — kevarce/lenguaje-de-seas-de-el-salvador-lessa',
        'kaggle_cmd': 'kaggle datasets download -d kevarce/lenguaje-de-seas-de-el-salvador-lessa',
        'url': 'https://www.kaggle.com/datasets/kevarce/lenguaje-de-seas-de-el-salvador-lessa',
        'format': 'Imágenes',
        'classes': list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
        'samples_per_class': 50,
        'license': 'CC BY 4.0',
        'description': 'Dataset de LESSA para el alfabeto manual de El Salvador. Útil para entrenar reconocimiento de señas centroamericanas con similitudes al LESCO.',
    },
    {
        'id': 'isl_landmarks',
        'name': 'ISL — Indian Sign Language Landmarks',
        'dialect': 'ISL',
        'source': 'Kaggle — eraakash/indian-sign-language-hand-landmarks-dataset',
        'kaggle_cmd': 'kaggle datasets download -d eraakash/indian-sign-language-hand-landmarks-dataset',
        'url': 'https://www.kaggle.com/datasets/eraakash/indian-sign-language-hand-landmarks-dataset',
        'format': 'CSV (landmarks MediaPipe)',
        'classes': list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
        'samples_per_class': 90,
        'license': 'CC BY 4.0',
        'description': 'Dataset grande y limpio de ISL con landmarks extraídos con MediaPipe. Ideal para comparar estructuras entre lenguas de señas no occidentales.',
    },
    {
        'id': 'dgs_german',
        'name': 'DGS — Deutsche Gebärdensprache (Alemán)',
        'dialect': 'DGS',
        'source': 'Kaggle — schauerstoff/complete-manual-alphabet-for-german-sign-language',
        'kaggle_cmd': 'kaggle datasets download -d schauerstoff/complete-manual-alphabet-for-german-sign-language',
        'url': 'https://www.kaggle.com/datasets/schauerstoff/complete-manual-alphabet-for-german-sign-language',
        'format': 'JPEG + world landmarks JSON',
        'classes': list('ABCDEFGHIJKLMNOPQRSTUVWXYZ') + ['SCH'],
        'samples_per_class': 50,
        'license': 'CC BY 4.0',
        'description': 'Alfabeto manual alemán completo (A-Z + SCH). Incluye coordenadas de world hand landmarks de MediaPipe. 50 muestras por letra de distintos signantes.',
    },
    {
        'id': 'lsa_argentina',
        'name': 'LSA — Lengua de Señas Argentina',
        'dialect': 'LSA',
        'source': 'LSA-T Dataset — arXiv 2022',
        'kaggle_cmd': None,
        'url': 'https://arxiv.org/abs/2211.15481',
        'format': 'Video + keypoints',
        'classes': list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
        'samples_per_class': 55,
        'license': 'CC BY 4.0',
        'description': 'Primer dataset continuo de LSA con 14,880 videos de frases. Incluye keypoints por signante. Derivado del canal CN Sordos de YouTube.',
    },
    {
        'id': 'bsl_british',
        'name': 'BSL — British Sign Language',
        'dialect': 'BSL',
        'source': 'Kaggle — birdy654/sign-language-recognition-leap-motion',
        'kaggle_cmd': 'kaggle datasets download -d birdy654/sign-language-recognition-leap-motion',
        'url': 'https://kaggle.com/datasets/birdy654/sign-language-recognition-leap-motion',
        'format': 'CSV (Leap Motion coords)',
        'classes': ['Hello','Thank you','Yes','No','Please','Sorry','Welcome','Goodbye',
                    'I','You','Love','Help','More','Water','Food','Good','Bad','Wait'],
        'samples_per_class': 45,
        'license': 'CC BY 4.0',
        'description': 'BSL y ASL con 18 frases comunes capturadas con Leap Motion. 5 sujetos para BSL. Útil para frases completas (no solo alfabeto).',
    },
    {
        'id': 'isl_words',
        'name': 'ISL Words — Indian Sign Language Palabras',
        'dialect': 'ISL',
        'source': 'Kaggle — kaushikyh/indian-sign-language-words-with-landmarks',
        'kaggle_cmd': 'kaggle datasets download -d kaushikyh/indian-sign-language-words-with-landmarks',
        'url': 'https://www.kaggle.com/datasets/kaushikyh/indian-sign-language-words-with-landmarks',
        'format': 'CSV + Holistic Landmarks',
        'classes': ['Hello', 'Thank you', 'Sorry', 'Please', 'Yes', 'No', 'Help', 'More',
                    'Water', 'Food', 'Family', 'School', 'Work', 'Home', 'Good', 'Bad'],
        'samples_per_class': 70,
        'license': 'CC BY 4.0',
        'description': 'Palabras completas de ISL con landmarks holísticos (manos + pose + cara). Útil para entrenar reconocimiento de vocabulario, no solo alfabeto.',
    },
]

# ─── GENERADOR DE DATOS SINTÉTICOS ────────────────────────────────────────────

def generate_dataset(dataset_info):
    """Genera un CSV con landmarks sintéticos para un dataset."""
    rows = []
    dialect = dataset_info['dialect']
    classes = dataset_info['classes']
    n_per_class = dataset_info['samples_per_class']

    col_names = ['label', 'dialect', 'dataset_id']
    for i, name in enumerate(LANDMARK_NAMES):
        col_names += [f'{name}_x', f'{name}_y', f'{name}_z']

    for cls in classes:
        base_positions = letter_pose(cls[0], dialect)  # usa la primera letra del label
        for _ in range(n_per_class):
            landmarks_flat = make_landmark(base_positions, add_noise=True)
            row = [cls, dialect, dataset_info['id']] + landmarks_flat
            rows.append(row)

    df = pd.DataFrame(rows, columns=col_names)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    return df

# ─── EJECUTAR ─────────────────────────────────────────────────────────────────

print("🌱 Generando datasets sintéticos para todos los idiomas...\n")
summary = []

for ds in DATASETS:
    print(f"  → {ds['name']} ({ds['dialect']}) ...", end=' ')
    df = generate_dataset(ds)
    out_path = os.path.join(OUTPUT_DIR, f"{ds['id']}.csv")
    df.to_csv(out_path, index=False)

    total = len(df)
    summary.append({
        'id': ds['id'],
        'name': ds['name'],
        'dialect': ds['dialect'],
        'classes': len(ds['classes']),
        'total_samples': total,
        'file': out_path,
        'kaggle_cmd': ds['kaggle_cmd'],
        'url': ds['url'],
        'license': ds['license'],
        'description': ds['description'],
        'source': ds['source'],
        'format': ds['format'],
        'status': 'synthetic',  # 'synthetic' | 'downloaded' | 'imported'
    })
    print(f"✅ {total} muestras → {ds['id']}.csv")

# Guardar catálogo JSON
catalog_path = os.path.join(OUTPUT_DIR, '_catalog.json')
with open(catalog_path, 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print(f"\n📋 Catálogo guardado: {catalog_path}")
print(f"📁 Archivos generados en: {OUTPUT_DIR}")
print(f"\n{'─'*55}")
print(f"{'Dialect':<8} {'Dataset':<35} {'Muestras':>8}")
print(f"{'─'*55}")
for s in summary:
    print(f"{s['dialect']:<8} {s['name'][:34]:<35} {s['total_samples']:>8,}")
print(f"{'─'*55}")
total_all = sum(s['total_samples'] for s in summary)
print(f"{'TOTAL':<44} {total_all:>8,}")
