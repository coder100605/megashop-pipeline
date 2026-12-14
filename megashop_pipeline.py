## ESAME PRATICO - DATA ENGINEERING PIPELINE (MegaShop)
## esercizi: 0 setup, 1 pandas vs dask, 2 etl pyspark, 3 grafico, 4 streaming (bonus)

import os
import glob
import shutil
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import dask.dataframe as dd
import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType

# spark 4 non parte con java 11, sul mac ho installato java 17 con brew
java17 = "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"
if os.path.exists(java17):
    os.environ["JAVA_HOME"] = java17
os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"  # toglie un warning fastidioso

# cosi i percorsi funzionano anche se lancio il file da vscode
CARTELLA = Path(__file__).parent
BASE_DIR = CARTELLA / "data_local"
PARQUET_DIR = BASE_DIR / "parquet"
JSON_DIR = BASE_DIR / "json"
OUTPUT_DIR = BASE_DIR / "processed_sales"

# metto True se voglio provare anche lo streaming (resta acceso per un po')
FAI_STREAMING = True
SECONDI_STREAMING = 60


############################################################
## STEP 0 - generazione dataset (codice del generator.py del docente)
############################################################

N_RECORDS = 500_000   # Modificabile
BATCH_SIZE = 100_000
RANDOM_SEED = 42


def ensure_clean_dirs():
    if os.path.exists(BASE_DIR):
        shutil.rmtree(BASE_DIR)
    os.makedirs(PARQUET_DIR, exist_ok=True)
    os.makedirs(JSON_DIR, exist_ok=True)


def generate_lookup_tables():
    print("Generazione Anagrafiche...")
    # Prodotti
    n_products = 5000
    products = pd.DataFrame({
        "product_id": np.arange(1, n_products+1, dtype=np.int32),
        "category": np.random.choice(["Electronics","Clothing","Home","Books","Beauty","Toys"], size=n_products),
        "price": np.round(np.random.lognormal(mean=3.0, sigma=1.0, size=n_products).astype(np.float32), 2)
    })

    # Clienti
    n_customers = 50_000
    customers = pd.DataFrame({
        "customer_id": np.arange(1, n_customers+1, dtype=np.int32),
        "signup_date": pd.to_datetime("2018-01-01") + pd.to_timedelta(np.random.randint(0, 2000, size=n_customers), unit='D'),
        "loyalty_tier": np.random.choice(["bronze","silver","gold","platinum"], size=n_customers, p=[0.6,0.25,0.1,0.05])
    })

    # Regioni
    regions = pd.DataFrame({
        "region_id": [1,2,3,4,5],
        "region_name": ["North","South","East","West","Central"]
    })

    products.to_parquet(PARQUET_DIR / "products.parquet", index=False)
    customers.to_parquet(PARQUET_DIR / "customers.parquet", index=False)
    regions.to_parquet(PARQUET_DIR / "regions.parquet", index=False)

    return products, customers, regions


def synthesize_transactions(products, customers, regions):
    print(f"Generazione Transazioni ({N_RECORDS})...")
    n_batches = (N_RECORDS + BATCH_SIZE - 1) // BATCH_SIZE
    start_ts = datetime(2020,1,1)

    for b in range(n_batches):
        cur_size = min(BATCH_SIZE, N_RECORDS - b*BATCH_SIZE)

        prod_idx = np.random.randint(0, len(products), size=cur_size)
        cust_idx = np.random.randint(0, len(customers), size=cur_size)
        region_idx = np.random.randint(0, len(regions), size=cur_size)

        qty = np.random.randint(1, 6, size=cur_size).astype(np.int8)

        df = pd.DataFrame({
            "transaction_id": [str(uuid.uuid4()) for _ in range(cur_size)],
            "customer_id": customers["customer_id"].values[cust_idx],
            "product_id": products["product_id"].values[prod_idx],
            "region_id": regions["region_id"].values[region_idx],
            "quantity": qty,
            "amount": (qty * products["price"].values[prod_idx]).astype(np.float32),
            "payment_type": np.random.choice(['CreditCard', 'PayPal', 'Cash', 'BankTransfer'], size=cur_size),
            "ts": [start_ts + timedelta(days=np.random.randint(0, 1000)) for _ in range(cur_size)]
        })

        df["year"] = pd.to_datetime(df["ts"]).dt.year
        df["month"] = pd.to_datetime(df["ts"]).dt.month

        df.to_parquet(PARQUET_DIR / f"transactions_batch_{b:04d}.parquet", index=False)

        df["ts"] = df["ts"].astype(str)
        df.to_json(JSON_DIR / f"transactions_part_{b:04d}.jsonl", orient="records", lines=True)

        print(f"Batch {b+1}/{n_batches} generato.")


def genera_dataset():
    # se i dati ci sono gia non li rigenero (ci mette un po')
    if PARQUET_DIR.exists() and JSON_DIR.exists():
        print("dataset gia presente in data_local, salto la generazione")
        return
    np.random.seed(RANDOM_SEED)
    ensure_clean_dirs()
    p, c, r = generate_lookup_tables()
    synthesize_transactions(p, c, r)
    print("Dataset generato in ./data_local")


############################################################
## ESERCIZIO 1 - Pandas vs Dask
############################################################

def esercizio1():
    print("\n===== ESERCIZIO 1 - PANDAS =====")
    # i file sono .jsonl (una riga = un record) quindi serve lines=True
    inizio = time.time()
    files = sorted(glob.glob(str(JSON_DIR / "*.jsonl")))
    totale = 0

    # con pandas devo leggere un file alla volta col for
    for f in files:
        df = pd.read_json(f, lines=True)
        somma = df["amount"].sum()
        totale += somma
        print(f"{os.path.basename(f)} -> somma amount: {somma:.2f}")

    print(f"TOTALE GENERALE: {totale:.2f}")
    print(f"tempo pandas: {time.time() - inizio:.2f} secondi")

    print("\n===== ESERCIZIO 1 - DASK =====")
    inizio = time.time()
    # con dask li leggo tutti insieme con il *
    ddf = dd.read_json(str(JSON_DIR / "*.jsonl"), lines=True)
    print("partizioni:", ddf.npartitions)

    # finche non faccio compute() dask non calcola niente (lazy)
    media = ddf.groupby("payment_type")["amount"].mean().compute()
    print("media amount per payment_type:")
    print(media.sort_values(ascending=False).round(2))
    print(f"tempo dask: {time.time() - inizio:.2f} secondi")


############################################################
## ESERCIZIO 2 - ETL con PySpark
############################################################

def crea_spark():
    spark = (SparkSession.builder
             .appName("MegaShop")
             .master("local[*]")
             .config("spark.sql.shuffle.partitions", "8")  # 200 di default sono troppe in locale
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")  # altrimenti stampa un sacco di log
    return spark


def esercizio2(spark):
    print("\n===== ESERCIZIO 2 - ETL PYSPARK =====")

    ## extract
    transazioni = spark.read.parquet(str(PARQUET_DIR / "transactions_batch_*.parquet"))
    prodotti = spark.read.parquet(str(PARQUET_DIR / "products.parquet"))
    regioni = spark.read.parquet(str(PARQUET_DIR / "regions.parquet"))
    print("righe transazioni:", transazioni.count())

    ## transform
    # join con prodotti per avere la categoria e con regioni per il nome
    vendite = (transazioni
               .join(prodotti.select("product_id", "category"), on="product_id")
               .join(regioni, on="region_id")
               .select("transaction_id",
                       "region_name",
                       "category",
                       F.round(F.col("amount").cast("double"), 2).alias("amount"),  # senza round uscivano decimali strani
                       "year"))

    vendite.printSchema()
    vendite.show(5, truncate=False)

    ## load
    # partitionBy crea una cartella per ogni anno (year=2020, year=2021...)
    vendite.write.mode("overwrite").partitionBy("year").parquet(str(OUTPUT_DIR))
    print("salvato in", OUTPUT_DIR)

    return vendite


############################################################
## ESERCIZIO 3 - Grafico fatturato per categoria
############################################################

def esercizio3(vendite):
    print("\n===== ESERCIZIO 3 - GRAFICO =====")
    fatturato = (vendite.groupBy("category")
                 .agg(F.round(F.sum("amount"), 2).alias("fatturato"))
                 .orderBy(F.desc("fatturato")))

    # toPandas solo sul risultato aggregato (6 righe), non su tutto il dataset!
    df_fatt = fatturato.toPandas()
    print(df_fatt)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(data=df_fatt, x="category", y="fatturato", color="steelblue")

    # scrivo il valore sopra ogni barra
    for barra, valore in zip(ax.patches, df_fatt["fatturato"]):
        ax.text(barra.get_x() + barra.get_width() / 2, barra.get_height(),
                f"{valore / 1_000_000:.2f} M", ha="center", va="bottom")

    plt.title("MegaShop - Fatturato totale per categoria")
    plt.xlabel("Categoria")
    plt.ylabel("Fatturato (€)")
    plt.tight_layout()
    plt.savefig(CARTELLA / "fatturato_per_categoria.png", dpi=150)
    print("grafico salvato in fatturato_per_categoria.png")
    plt.close()  # se voglio vederlo a video metto plt.show() al posto di close


############################################################
## ESERCIZIO 4 (bonus) - Streaming
############################################################

def esercizio4(spark):
    print("\n===== ESERCIZIO 4 - STREAMING =====")
    # nello streaming lo schema va scritto a mano
    schema = StructType([
        StructField("transaction_id", StringType()),
        StructField("customer_id", IntegerType()),
        StructField("product_id", IntegerType()),
        StructField("region_id", IntegerType()),
        StructField("quantity", IntegerType()),
        StructField("amount", DoubleType()),
        StructField("payment_type", StringType()),
        StructField("ts", StringType()),
        StructField("year", IntegerType()),
        StructField("month", IntegerType()),
    ])

    # maxFilesPerTrigger=1 -> legge un file per volta, cosi si vede il conteggio che sale
    stream = (spark.readStream
              .schema(schema)
              .option("maxFilesPerTrigger", 1)
              .json(str(JSON_DIR)))

    regioni = spark.read.parquet(str(PARQUET_DIR / "regions.parquet"))

    conteggio = (stream.join(regioni, on="region_id")
                 .groupBy("region_name")
                 .count()
                 .orderBy("region_name"))

    # complete = ogni volta ristampa tutta la tabella aggiornata
    query = (conteggio.writeStream
             .outputMode("complete")
             .format("console")
             .trigger(processingTime="5 seconds")
             .start())

    print(f"ascolto la cartella {JSON_DIR} per {SECONDI_STREAMING} secondi")
    print("per provarlo copiare un file .jsonl nella cartella json con un nome nuovo")
    query.awaitTermination(SECONDI_STREAMING)
    query.stop()
    print("streaming fermato")


############################################################

if __name__ == "__main__":
    genera_dataset()
    esercizio1()

    spark = crea_spark()
    vendite = esercizio2(spark)
    esercizio3(vendite)

    if FAI_STREAMING:
        esercizio4(spark)

    spark.stop()
    print("\nfinito!")
